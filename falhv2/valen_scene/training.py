"""Keep the official training code and its CUDA dependencies outside FALHv2."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .dataset import check, questions
from .workspace import read_json, save_json


def native_model(path):
    cfg = read_json(path / "config.json")
    if (cfg.get("model_type") != "valen_qwen" or not cfg.get("valen_grounding")
            or cfg.get("valen_full_attention_mask") != "bbox_blocks"
            or cfg.get("auto_map", {}).get("AutoModel", "").endswith("WithLoRA")):
        raise ValueError("请指定带定位头的完整 Valen-Decision-1.5 原生模型目录")
    files = ["modeling_valen.py", "tokenizer.json", "processor_config.json"]
    index = path / "model.safetensors.index.json"
    files += sorted(set(read_json(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    for name in files:
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise ValueError(f"模型文件缺失 {path/name}，复制 HF 缓存时需要展开软链接")
    return cfg


def validation_view(root, target):
    # Valen's classifier evaluator divides logits by temperature. A box is not a
    # probability vector. Keep the question as context and evaluate boxes via score.
    with (root / "val.jsonl").open(encoding="utf-8") as src, target.open("w", encoding="utf-8") as dst:
        for line in src:
            record = json.loads(line)
            record["targets"].pop("region", None)
            part = record["request"]["state"]["messages"][0]["content"][0]
            media = str(root / record["assets"][0]["path"])
            part["image_url"]["url"] = media
            record["assets"][0]["path"] = media
            dst.write(json.dumps(record, ensure_ascii=False)+"\n")


def execute(repo, args):
    argv = [sys.executable, *map(str, args)]
    print(shlex.join(argv), flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(repo)+os.pathsep+os.environ.get("PYTHONPATH", ""))
    result = subprocess.run(argv, cwd=repo, env=env)
    if result.returncode:
        raise RuntimeError(f"上游命令失败，退出码 {result.returncode}，见上方日志")


def train(a):
    repo, data, base, job = (p.expanduser().resolve() for p in (a.repo, a.data, a.base, a.out))
    checked = check(data, ("train", "val"))
    if checked["demo"] and not a.smoke:
        raise ValueError("演示集仅供 --smoke 单步检查，请用真实标注训练")
    if a.rank < 1 or a.epochs < 1 or a.tokens < 1:
        raise ValueError("rank、epochs、tokens 必须为正")
    native_model(base)
    cfg = read_json(repo / "configs/train/qwen/sft_finetune_lora.json")
    cfg["model"].update(model_path=str(base), finetuning_type="lora", dtype="bf16",
                        attn_implementation="sdpa")
    cfg["data"]["path"] = str(data / "train.jsonl")
    training = cfg["training"]
    training.update(method="sft", stage="joint", lora_rank=a.rank, lora_alpha=2*a.rank,
                    epochs=a.epochs, output=str(job / "run"), tokens_per_step=a.tokens,
                    seed=a.seed, microbatch_size=1, gradient_checkpointing=True)
    training.pop("max_steps", None)
    if a.smoke:
        training.update(max_steps=1, save_every=1)
    commands = [["-m", "valen.train", "--config", str(job / "config.json")],
                ["-m", "valen.evaluate", "--checkpoint", str(job / "run/latest"),
                 "--data", str(job / "val-decisions.jsonl"), "--output", str(job / "validation")]]
    manifest = dict(repo=str(repo), data=str(data), base=str(base), smoke=a.smoke, commands=commands)
    if job.exists():
        if ((job / "run").exists() or not (job / "job.json").is_file()
                or read_json(job / "job.json") != manifest or read_json(job / "config.json") != cfg):
            raise ValueError("已有不同任务或训练记录，请换一个 --out")
    job.mkdir(parents=True, exist_ok=True)
    validation_view(data, job / "val-decisions.jsonl")
    save_json(job / "config.json", cfg)
    save_json(job / "job.json", manifest)
    if a.execute_training:
        execute(repo, ["-c", "from valen.data.schema import read_jsonl; import sys; "
                       "print([len(read_jsonl(p)) for p in sys.argv[1:]])",
                       data / "train.jsonl", data / "val.jsonl", job / "val-decisions.jsonl"])
        for command in commands:
            execute(repo, command)
        if not (job / "run/latest/checkpoint.pt").is_file():
            raise RuntimeError("训练没有生成完整检查点")
    return dict(job=str(job), data=checked, smoke=a.smoke,
                status="训练与分类验证已完成" if a.execute_training else "已写入配置，追加 --run 开始执行")


def export_checks(data, folder):
    """A small repeat-frame clip checks serialization parity, never video accuracy."""
    import av
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=False)
    with (data / "val.jsonl").open(encoding="utf-8") as f:
        record = next(json.loads(line) for line in f if json.loads(line)["meta"]["stage"] == "inspect")
    image = data / record["assets"][0]["path"]
    clip = folder / "probe.mp4"
    with Image.open(image) as source, av.open(str(clip), "w") as container:
        rgb = source.convert("RGB")
        rgb.thumbnail((640, 480))
        rgb = rgb.resize(tuple(max(2, s-s%2) for s in rgb.size))
        stream = container.add_stream("mpeg4", rate=4)
        stream.width, stream.height = rgb.size
        stream.pix_fmt = "yuv420p"
        for _ in range(8):
            for packet in stream.encode(av.VideoFrame.from_image(rgb)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    query = record["meta"]["query"]
    qs = questions(query)
    qs.pop("region")
    qs.update(questions(query, True))
    for name, kind, path in [("general", "image_url", image), ("video", "video_url", clip)]:
        part = {"type": kind, kind: {"url": str(path.resolve())}}
        state = {"messages": [{"role": "user", "content": [part]}]}
        probe = {"group_id": "export-check", "request": {"state": state, "questions": qs}}
        (folder / f"{name}.jsonl").write_text(json.dumps(probe, ensure_ascii=False)+"\n", encoding="utf-8")


def merge(a):
    job, out = a.job.resolve(), a.out.resolve()
    settings = read_json(job / "job.json")
    if settings["smoke"]:
        raise ValueError("单步检查不能发布，请使用完整训练任务")
    ckpt = job / "run/latest"
    if not (ckpt / "checkpoint.pt").is_file():
        raise ValueError(f"未找到训练权重 {ckpt}")
    last = json.loads((job / "run/metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    if last.get("epoch_fraction") != 1:
        raise ValueError("官方合并工具要求完整 epoch 末尾的检查点")
    if out.exists():
        raise ValueError("导出目录已存在，请换新目录")
    repo = Path(settings["repo"])
    work = job / ("merge-"+out.name)
    if a.checks:
        checks = a.checks.resolve()
    else:
        checks = work / "probes"
        export_checks(Path(settings["data"]), checks)
    for name in ("general.jsonl", "video.jsonl"):
        if not (checks / name).is_file():
            raise ValueError(f"缺少校验材料 {name}")
    execute(repo, ["scripts/export/qwen/merge_checkpoint.py", "--checkpoint", ckpt, "--output", out,
                   "--work", work, "--runtime-source", repo, "--validation-data", checks,
                   "--attn-implementation", "sdpa"])
    native_model(out)
    if not read_json(out / "COMPLETE.json").get("validated"):
        raise ValueError("未通过合并一致性验证")
    return {"model": str(out), "next": "复制完整目录到 RealMan，再使用 candidate 验证"}


def register(commands):
    p = commands.add_parser("train", help="生成 LoRA 训练配置，--run 才启动官方训练和分类验证")
    for key in ("repo", "data", "base", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="只做一个更新步骤")
    p.add_argument("--run", dest="execute_training", action="store_true", help="实际执行，需独立训练环境")
    p.set_defaults(run=train)
    p = commands.add_parser("merge", help="合并完整轮次的检查点，校验重载一致性")
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checks", type=Path, help="官方 general.jsonl 与 video.jsonl 所在目录")
    p.set_defaults(run=merge)
