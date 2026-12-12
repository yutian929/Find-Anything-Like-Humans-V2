"""Pack aligned RealMan frames without writing one file per timestamp on the robot."""
import argparse
import importlib.util
from io import BytesIO
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zipfile


def options(parser):
    parser.add_argument("--prepare", type=Path,
                        default=Path.home() / "ssd/l2_ros2_recording/replay_l2/prepare_mcap.py")
    parser.add_argument("--period", type=float, default=.5)
    parser.add_argument("--begin", type=float, default=0.)
    parser.add_argument("--duration", type=float)


def write_archive(a):
    # Invoked with the ROS Humble system interpreter, never the training environment.
    import numpy as np

    spec = importlib.util.spec_from_file_location("prepare_mcap", a.prepare)
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    start = round(a.begin * 1e9)
    stop = None if a.duration is None else start + round(a.duration * 1e9)
    chosen, calib, poses, t0 = prep.capture(a.bag, start, stop, round(a.period * 1e9))
    if not chosen:
        raise ValueError("所选时段无彩色帧")
    count = 0
    with zipfile.ZipFile(a.out, "x") as z:
        for meta, arrays in prep.align(a.bag, chosen, calib, poses, t0):
            buf = BytesIO()
            np.savez_compressed(buf, **arrays, timestamp_ns=meta["timestamp_ns"], frame_id=meta["index"])
            z.writestr(f"{meta['index']:09d}.npz", buf.getvalue())
            count += 1
    if not count:
        raise ValueError("没有同步的 RGB-D 和位姿，请检查录制")
    print(f"对齐 {count}/{len(chosen)} 帧")


def pack(a, target=None):
    out = (target or a.out).expanduser().resolve()
    if out.suffix.lower() != ".zip" or out.exists():
        raise ValueError("请指定一个新的 .zip 文件")
    if (not math.isfinite(a.begin) or a.begin < 0 or not math.isfinite(a.period) or a.period < 1e-9
            or (a.duration is not None and (not math.isfinite(a.duration) or a.duration <= 0))):
        raise ValueError("采样间隔、时长应为正，开始时间不能为负")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / "aligned.zip"
        cmd = ["bash", "-c", 'source /opt/ros/humble/setup.bash && exec /usr/bin/python3 -B "$@"',
               "pack", str(Path(__file__).resolve()), "--bag", str(a.bag.resolve()),
               "--prepare", str(a.prepare.resolve()), "--period", str(a.period),
               "--begin", str(a.begin), "--out", str(tmp)]
        if a.duration is not None:
            cmd.extend(["--duration", str(a.duration)])
        if subprocess.run(cmd).returncode:
            raise RuntimeError("抽帧失败，请检查 ROS Humble、prepare_mcap.py 和录制元数据")
        tmp.rename(out)
    return {"archive": str(out), "bytes": out.stat().st_size}


def arguments(p):
    p.add_argument("--bag", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    options(p)


def register(commands):
    p = commands.add_parser("pack", help="将 MCAP 录制导出为单个对齐的 ZIP 文件")
    arguments(p)
    p.set_defaults(run=pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    arguments(parser)
    write_archive(parser.parse_args())
