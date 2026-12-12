"""Test a second native Valen server without editing the original service or maps."""
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen

from .dataset import check
from .training import native_model
from .workspace import save_json


def validate_thresholds(a):
    if not all(0 <= t <= 1 for t in (a.predicate_min, a.bbox_min)):
        raise ValueError("阈值应为 0–1")
    if not 1024 <= a.port <= 65535:
        raise ValueError("端口无效")


def candidate(a):
    import yaml
    from falhv2.config import load_config

    validate_thresholds(a)
    model, out = a.model.expanduser().resolve(), a.out.resolve()
    native_model(model)
    source = Path(__file__).resolve().parents[2] / "configs"
    if a.port in (18761, 18765, 18766, 18767, 18778):
        raise ValueError("请选择独立端口，推荐 18775")
    if out.exists():
        raise ValueError(f"配置目录已存在，可直接使用 {out/'falhv2.yaml'} 或选新目录")
    shutil.copytree(source, out)
    file = out / "L4_capabilities.yaml"
    body = yaml.safe_load(file.read_text(encoding="utf-8"))
    body["visual-search"].update(hf_model_id=str(model), model_alias=model.name,
                                 endpoint=f"http://127.0.0.1:{a.port}/v1/decisions",
                                 auto_cuda_fallback=False, predicate_min=a.predicate_min, bbox_min=a.bbox_min)
    file.write_text(yaml.safe_dump(body, allow_unicode=True, sort_keys=False), encoding="utf-8")
    config = out / "falhv2.yaml"
    load_config(config)
    return {"config": str(config), "model": str(model), "port": a.port,
            "start": ["python", "-m", "falhv2.cli", "--config", str(config), "valen-serve"]}


def iou(a, b):
    def area(c):
        return max(0, c[2]-c[0]) * max(0, c[3]-c[1])
    inside = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inside / (area(a)+area(b)-inside)


def summarize(rows, predicate, bbox):
    full = [r for r in rows if r["stage"] == "inspect"]
    crops = [r for r in rows if r["stage"] == "verify"]
    positives = [r for r in full if r["positive"]]
    negatives = [r for r in full if not r["positive"]]

    def passed(r):
        return r["present"] >= predicate and r["bbox_confidence"] >= bbox and r["valid_box"]

    def accepted(r):
        return passed(r) and r["choice"] == "match"

    def metric(n, d):
        return dict(count=n, total=d, rate=n/d if d else None)

    return dict(predicate_min=predicate, bbox_min=bbox,
                correct_localization=metric(sum(accepted(r) and r["iou"] >= .5 for r in positives), len(positives)),
                false_alarm=metric(sum(accepted(r) for r in negatives), len(negatives)),
                gate_recall=metric(sum(passed(r) for r in positives), len(positives)),
                wrong_instance_or_box=sum(accepted(r) and r["iou"] < .5 for r in positives),
                verification_calls=sum(passed(r) for r in full),
                crop_accuracy=metric(sum(r["choice"] == r["expected"] for r in crops), len(crops)))


def predict(client, record, bgr, predicate, bbox, grid):
    from falhv2.capabilities.visual_search.service import inspection_crop

    meta = record["meta"]
    query = meta["query"]
    row = dict(meta, group=record["group_id"])
    start = time.perf_counter()
    if meta["stage"] == "verify":
        probs = record["targets"]["identity"]["probabilities"]
        row.update(choice=client.verify(bgr, query), expected=max(probs, key=probs.get))
        return row
    answer = client.inspect(bgr, query)
    box, crop = inspection_crop(bgr, answer, predicate, bbox)
    valid = box[2] > box[0] and box[3] > box[1]
    choice = client.verify(crop, query) if crop is not None else None
    elapsed = time.perf_counter()-start
    gold = record["targets"].get("region", {}).get("bbox")
    row.update(answer, positive=gold is not None, expected_box=gold,
               iou=iou(answer["bbox"], gold) if gold else None,
               valid_box=valid, bbox_xyxy_px=box, choice=choice, seconds=elapsed,
               verified_in_pipeline=crop is not None)
    if grid and valid and crop is None:
        x0, y0, x1, y1 = box
        row["choice"] = client.verify(bgr[y0:y1, x0:x1], query)
    return row


def score(a):
    import cv2
    import numpy as np
    from falhv2.capabilities.visual_search.valen_client import HttpValenClient

    validate_thresholds(a)
    if a.grid and a.split != "val":
        raise ValueError("阈值搜索只允许在验证集上进行")
    if a.out.exists():
        raise ValueError("报告已存在，请换新目录")
    data = check(a.data, (a.split,))
    url = f"http://127.0.0.1:{a.port}"
    with urlopen(url+"/health", timeout=5) as response:
        health = json.load(response)
    if health.get("status") != "ok" or not health.get("model"):
        raise ValueError("请检查原生 Valen 服务")
    if a.expect and a.expect != health["model"]:
        raise ValueError(f"实际模型 {health['model']} 与预期不一致")
    client = HttpValenClient(url+"/v1/decisions", model=health["model"])
    results = []
    with (a.data / (a.split+".jsonl")).open(encoding="utf-8") as src:
        for line in src:
            record = json.loads(line)
            path = a.data / record["meta"]["raw"]
            bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"读取图像失败 {path}")
            results.append(predict(client, record, bgr, a.predicate_min, a.bbox_min, a.grid))
    secs = [r["seconds"] for r in results if r["stage"] == "inspect"]
    report = dict(server=health, split=a.split, demo=data["demo"], data=str(a.data.resolve()),
                  metrics=summarize(results, a.predicate_min, a.bbox_min),
                  seconds_p50_p95=np.percentile(secs, [50, 95]).tolist() if secs else None)
    if a.grid:
        report["val_grid"] = [summarize(results, p, b) for p in (.40, .55, .65, .75, .85)
                              for b in (.25, .40, .50, .65)]
    a.out.mkdir(parents=True)
    with (a.out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in results:
            stream.write(json.dumps(r, ensure_ascii=False)+"\n")
    save_json(a.out / "report.json", report)
    return {"report": str(a.out/"report.json"), **{k:v for k,v in report.items() if k!="val_grid"}}


def register(commands):
    for name, help_text, run in (("candidate", "生成隔离的 FALHv2 配置", candidate),
                                 ("score", "对独立服务进行端到端帧级评估", score)):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--port", type=int, default=18775)
        p.add_argument("--predicate-min", type=float, default=.65)
        p.add_argument("--bbox-min", type=float, default=.50)
        p.add_argument("--out", type=Path, required=True)
        if name == "candidate":
            p.add_argument("--model", type=Path, required=True)
        else:
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--expect", help="服务 /health 中的完整模型路径或模型 ID")
            p.add_argument("--split", choices=["val", "test"], default="val")
            p.add_argument("--grid", action="store_true", help="补跑未过阈值的框并报告验证集门槛对照")
        p.set_defaults(run=run)
