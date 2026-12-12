"""Convert RealMan captures to immutable frames and metadata. No live services."""
import math
from pathlib import Path
import re
import subprocess
import tempfile

from .workspace import read_json, save_json


def session_dir(work, name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,100}", name):
        raise ValueError("录制名只允许字母、数字、中文、下划线或连字符")
    return work / "sessions" / name


def load_image(path):
    import numpy as np
    from PIL import Image, ImageOps

    if path.suffix.lower() != ".npz":
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB"), None
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb"]
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"{path} RGB 应为 H×W×3 uint8")
        depth = data["depth_mm"]
        K = data["intrinsics"]
        pose = data["T_map_camera"]
        if (depth.shape != rgb.shape[:2] or K.shape != (3, 3) or pose.shape != (4, 4)
                or not np.isfinite(K).all() or not np.isfinite(pose).all()
                or min(K[0, 0], K[1, 1]) <= 0):
            raise ValueError(f"{path} 无法对齐 RGB-D、相机内参和位姿")
        return Image.fromarray(rgb), dict(depth_mm=depth, intrinsics=K, T_map_camera=pose,
                                          timestamp_ns=int(data["timestamp_ns"]))


def ingest(source, work, name, group, split, queries, dedup, limit=None):
    import numpy as np
    from PIL import Image

    directory = session_dir(work, name)
    group = group.strip()
    if not group or split not in ("train", "val", "test") or not queries:
        raise ValueError("需要场景组、划分和查询词")
    if not 0 <= dedup <= 255 or (limit is not None and limit < 1):
        raise ValueError("去重阈值必须在 0 到 255 之间，limit 必须为正")
    if directory.exists():
        raise ValueError(f"已有录制 {name}，请换名以保护标注")
    for path in (work / "sessions").glob("*/session.json"):
        other = read_json(path)
        if other["group"] == group and other["split"] != split:
            raise ValueError(f"场景组 {group} 已属于 {other['split']}，禁止跨集")
    paths = sorted(p for p in source.iterdir()
                   if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".npz"})
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        previous = None
        frames = []
        skipped = 0
        for path in paths:
            image, geometry = load_image(path)
            thumb = np.asarray(image.resize((40, 30), Image.Resampling.BILINEAR), dtype=float)
            if previous is not None and np.abs(thumb - previous).mean() < dedup:
                skipped += 1
                continue
            previous = thumb
            stem = f"{len(frames):06d}"
            image.save(staging / f"{stem}.png")
            item = dict(file=f"{stem}.png", source=path.name, width=image.width, height=image.height)
            if geometry is not None:
                item.update(geometry=f"{stem}.npz", timestamp_ns=str(geometry["timestamp_ns"]))
                np.savez_compressed(staging / item["geometry"], **geometry)
            frames.append(item)
            if limit is not None and len(frames) >= limit:
                break
        if not frames:
            raise ValueError("没有可用的 JPG、PNG 或 RGB-D NPZ")
        save_json(staging / "session.json", dict(name=name, group=group, split=split,
                                                  queries=queries, frames=frames, demo=False))
        staging.rename(directory)
    return dict(session=name, split=split, frames=len(frames), skipped=skipped, path=str(directory))


def run(args):
    queries = list(dict.fromkeys(s.strip() for s in re.split("[,，]", args.queries) if s.strip()))
    params = (args.work, args.session, args.group, args.split, queries, args.dedup, args.limit)
    if args.source:
        return ingest(args.source, *params)
    if not all(math.isfinite(x) for x in (args.period, args.begin)) or args.period <= 0 or args.begin < 0:
        raise ValueError("采样间隔必须为正，开始时间不能为负")
    if session_dir(args.work, args.session).exists():
        raise ValueError("录制名已存在")
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        aligned = Path(tmp) / "aligned"
        command = ["bash", "-c", 'source /opt/ros/humble/setup.bash && exec /usr/bin/python3 -B "$@"',
                   "extract", str(args.prepare.resolve()), "--bag", str(args.bag.resolve()),
                   "--output", str(aligned), "--period-s", str(args.period), "--begin-s", str(args.begin)]
        if args.duration is not None:
            command.extend(["--duration-s", str(args.duration)])
        if subprocess.run(command).returncode:
            raise RuntimeError("MCAP 抽帧失败，请检查 Humble、prepare_mcap.py 和录制元数据")
        return ingest(aligned, *params)


def register(commands):
    p = commands.add_parser("ingest", help="导入图片目录、已对齐 NPZ 或 RealMan MCAP 录制目录")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="图片或 NPZ 目录")
    group.add_argument("--bag", type=Path, help="含 metadata.yaml 的 ROS2 包目录")
    p.add_argument("--prepare", type=Path, default=Path.home() / "ssd/l2_ros2_recording/replay_l2/prepare_mcap.py")
    p.add_argument("--period", type=float, default=0.5)
    p.add_argument("--begin", type=float, default=0)
    p.add_argument("--duration", type=float)
    p.add_argument("--session", required=True, help="每次录制的唯一名称")
    p.add_argument("--group", required=True, help="同房间、同实物的相邻录制使用同组")
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--queries", required=True, help="逗号分隔，如 纸杯,矿泉水瓶")
    p.add_argument("--dedup", type=float, default=2.0, help="与上个保留帧的缩略图平均绝对差，0 关闭")
    p.add_argument("--limit", type=int)
    p.set_defaults(run=run)
