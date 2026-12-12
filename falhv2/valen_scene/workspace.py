"""Session files are independent of live map state."""
import json
import os
from pathlib import Path
import tempfile


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def demo(args):
    """An independent, synthetic fixture. No sensor or model access."""
    from PIL import Image, ImageDraw

    paths = []
    for n, split in enumerate(("train", "val", "test")):
        name = f"demo-{split}"
        directory = args.work / "sessions" / name
        path = directory / "session.json"
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=False)
            image = Image.new("RGB", (640, 480), (236, 239, 241))
            x = 90 + n * 89
            draw = ImageDraw.Draw(image)
            draw.rectangle((x, 160, x+89, 299), fill=(28, 94, 170+12*n))
            draw.ellipse((400, 130, 520, 250), fill=(207, 90+12*n, 38))
            image.save(directory / "000000.png")
            rect = [x, 160, x+90, 300]
            save_json(directory / "labels.json", [
                dict(index=0, query="蓝色矩形", visibility=2, box=rect,
                     crops=[dict(box=rect, choice="match"),
                            dict(box=[400, 130, 521, 251], choice="other")]),
                dict(index=0, query="绿色三角形", visibility=0, box=None, crops=[])])
            save_json(path, {"name": name, "group": name, "split": split, "demo": True,
                             "queries": ["蓝色矩形", "绿色三角形"],
                             "frames": [{"file": "000000.png", "width": 640, "height": 480}]})
        paths.append(str(path))
    return {"demo": paths, "note": "合成样本仅用于检查流程"}


def register(commands):
    p = commands.add_parser("demo", help="创建独立合成示例")
    p.set_defaults(run=demo)
