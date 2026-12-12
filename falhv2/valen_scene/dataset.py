"""Build transportable Valen JSONL from explicitly reviewed labels."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile

from PIL import Image

from falhv2.valen_questions import inspect_questions, verify_questions
from .annotations import labels, validate
from .workspace import read_json, save_json

SPLITS = ("train", "val", "test")


def questions(query, crop=False):
    """Mirror Decisions.to_internal without importing a Transformers model."""
    result = {}
    for q in (verify_questions if crop else inspect_questions)(query):
        item = {"type": q["type"], "instructions": q["instructions"]}
        if q["type"] == "predicate":
            item["type"] = "noul"
        elif q["type"] == "score":
            item["criteria"] = [level["description"] for level in q["levels"]]
        elif q["type"] == "bbox":
            item["image"] = q["image"]
        elif q["type"] == "choice":
            item["criteria"] = {c["value"]: c["description"] for c in q["choices"]}
        result[q["name"]] = item
    return result


def onehot(keys, value):
    if value not in keys:
        raise ValueError(f"未知标签 {value}")
    return {"probabilities": {k: int(k == value) for k in keys}}


def records(session, row, image):
    q = row["query"]
    v = row["visibility"]
    targets = {"present": onehot(["true", "false"], "true" if v else "false"),
               "visibility": onehot(["0", "1", "2"], str(v))}
    if v:
        targets["region"] = {"bbox": [x / image.size[i % 2] for i, x in enumerate(row["box"])]}
    frame = session["frames"][row["index"]]
    meta = dict(query=q, domain="falhv2", modality="image", language_bucket="zh",
                session=session["name"], frame=row["index"], timestamp_ns=frame.get("timestamp_ns"))
    yield image, questions(q), targets, dict(meta, stage="inspect")
    for c in row["crops"]:
        qs = questions(q, crop=True)
        target = onehot(qs["identity"]["criteria"], c["choice"])
        yield image.crop(c["box"]), qs, {"identity": target}, dict(meta, stage="verify", crop=c["box"])


def add_media(out, image):
    # Preserve a lossless copy for live-client replay. It performs its own JPEG encoding.
    raw = BytesIO()
    image.save(raw, format="JPEG", quality=90, subsampling=2)
    data = raw.getvalue()
    digest = sha256(data).hexdigest()
    jpg = f"media/{digest}.jpg"
    # A lossy hash is insufficient to key the original PNG.
    png = "raw/" + sha256(str(image.size).encode()+image.tobytes()).hexdigest() + ".png"
    if not (out / png).exists():
        image.save(out / png)
    if not (out / jpg).exists():
        (out / jpg).write_bytes(data)
    return {"path": jpg, "sha256": digest}, png


def unique_split(owners, item, split):
    if owners.setdefault(item, split) != split:
        raise ValueError(f"{item} 同时出现在 {owners[item]} 和 {split}，请重新划分")


def export(work, dest, demo=False):
    if dest.exists():
        raise ValueError(f"输出已存在，请使用新目录 {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "dataset"
        (out / "media").mkdir(parents=True)
        (out / "raw").mkdir()
        rows = {split: [] for split in SPLITS}
        counts = {split: Counter() for split in SPLITS}
        owners = {}
        coverage = {}
        for path in sorted((work / "sessions").glob("*/session.json")):
            session = read_json(path)
            if bool(session["demo"]) != demo:
                continue
            split, group = session["split"], session["group"]
            unique_split(owners, ("group", group), split)
            used = set()
            for row in sorted(labels(path.parent), key=lambda r: (r["index"], r["query"])):
                validate(row, session)
                pair = row["index"], row["query"]
                if pair in used:
                    raise ValueError(f"重复标注 {path} {pair}")
                used.add(pair)
                f = session["frames"][row["index"]]
                with Image.open(path.parent / f["file"]) as source:
                    if source.size != (f["width"], f["height"]):
                        raise ValueError("原图尺寸与标注不符")
                    for im, qs, targets, meta in records(session, row, source.convert("RGB")):
                        asset, raw = add_media(out, im)
                        unique_split(owners, ("image", asset["sha256"]), split)
                        unique_split(owners, ("raw", raw), split)
                        msg = {"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": asset["path"]}}]}
                        rid = f"{split}-{len(rows[split]):07d}"
                        rec = dict(group_id=group, request=dict(state={"messages": [msg]}, questions=qs),
                                   targets=targets, assets=[asset], meta=dict(meta, raw=raw, record_id=rid))
                        rows[split].append(rec)
                        if "identity" in targets:
                            label = next(k for k, val in targets["identity"]["probabilities"].items() if val)
                            counts[split]["crop_"+label] += 1
                        else:
                            counts[split]["positive" if row["visibility"] else "absent"] += 1
            coverage[session["name"]] = dict(split=split, group=group, reviewed=len(used),
                                             total=len(session["frames"])*len(session["queries"]))
        if not any(rows.values()):
            raise ValueError("没有已审核标注。演示数据请单独使用 build --demo")
        for split, items in rows.items():
            if items:
                with (out / (split+".jsonl")).open("w", encoding="utf-8", newline="\n") as stream:
                    for item in items:
                        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+"\n")
        summary = dict(demo=demo, counts=counts, sessions=coverage)
        save_json(out / "summary.json", summary)
        out.rename(dest)
    return summary


def check(root, required=()):
    """Fail before training if data has been split incorrectly or was copied incompletely."""
    summary = read_json(root / "summary.json")
    owners, sizes = {}, {}
    for split in SPLITS:
        source = root / (split+".jsonl")
        expected = sum(summary["counts"][split].values())
        if not source.is_file() and not expected and split not in required:
            continue
        n = 0
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                rec = json.loads(line)
                asset = rec["assets"][0]
                url = rec["request"]["state"]["messages"][0]["content"][0]["image_url"]["url"]
                if not rec["targets"] or url != asset["path"]:
                    raise ValueError(f"{source} 第 {n+1} 行缺少监督或图片路径不符")
                digest = sha256((root / url).read_bytes()).hexdigest()
                if digest != asset["sha256"]:
                    raise ValueError(f"图片发生变化 {url}")
                unique_split(owners, ("group", rec["group_id"]), split)
                unique_split(owners, ("image", digest), split)
                n += 1
        if not n or n != expected:
            raise ValueError(f"{split} 数据为空或与统计不符")
        sizes[split] = n
    if not sizes:
        raise ValueError("找不到可用的 JSONL 文件")
    return dict(demo=summary["demo"], sizes=sizes)


def register(commands):
    p = commands.add_parser("build", help="导出人工确认的整图与裁剪 JSONL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--demo", action="store_true", help="只导出演示样本")
    p.set_defaults(run=lambda a: export(a.work, a.out, a.demo))
    p = commands.add_parser("check", help="检查分组、媒体与条数")
    p.add_argument("--data", type=Path, required=True)
    p.set_defaults(run=lambda a: check(a.data))
