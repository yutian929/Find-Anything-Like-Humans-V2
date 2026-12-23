#!/usr/bin/env python3
"""Record FALHv2 L2 inputs losslessly and replay them to a dedicated ACK receiver."""
import argparse
import contextlib
import hashlib
import math
from pathlib import Path
import shutil
import signal
import sqlite3
import sys
import time
import uuid

import msgpack
import zmq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from falhv2.robot_adapter.stream import decode_rgbd_pose, decode_slam_grid

RGB, GRID, CONTROL = b"rgbd.pose", b"slam.grid", b"replay.control"
REPLAY = "ipc:///tmp/falhv2_recording_replay.ipc"
DEFAULT = Path("/rm_nvme/recordings/falhv2/datasets")
ORDER = "SELECT stamp,topic,payload,digest FROM packets ORDER BY stamp,topic DESC"


def decode(parts):
    if parts[0] == RGB:
        return decode_rgbd_pose(parts)
    return decode_slam_grid(parts)


def record(args):
    from falhv2.config import load_config
    endpoint = load_config(str(args.config)).l2["stream_endpoint"]
    args.out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.out).free < args.reserve_gib * 2**30:
        raise RuntimeError("可用空间低于预留值，请更换输出目录")
    path = args.out / (time.strftime("l2_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6] + ".sqlite3")
    path.touch(mode=0o600, exist_ok=False)
    print(f"文件 {path}\n订阅 {endpoint}，按 Ctrl+C 结束", flush=True)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    frames = grids = skipped = 0
    last_stamp = 0
    last_grid = map_id = None
    with contextlib.closing(sqlite3.connect(path)) as db, zmq.Context() as ctx, ctx.socket(zmq.SUB) as sub:
        db.execute("CREATE TABLE packets(stamp INTEGER,topic BLOB,payload BLOB,digest BLOB)")
        db.execute("CREATE INDEX timeline ON packets(stamp,topic DESC)")
        sub.linger = 0
        sub.rcvhwm = 16
        for topic in (RGB, GRID):
            sub.setsockopt(zmq.SUBSCRIBE, topic)
        sub.connect(endpoint)
        start = last_rgb = report = time.monotonic()
        commit = start
        try:
            while not stopped:
                now = time.monotonic()
                if args.seconds and now - start >= args.seconds:
                    break
                if now - last_rgb > 30:
                    raise RuntimeError("30 秒未收到有效 RGB-D，请检查 robot-adapter")
                if now - commit >= 1:
                    db.commit()
                    if shutil.disk_usage(path.parent).free < args.reserve_gib * 2**30:
                        raise RuntimeError("已到磁盘预留空间阈值，停止录制")
                    commit = now
                if now - report >= 5:
                    print(f"{now-start:.1f}s RGB-D={frames} 栅格={grids} 重复或乱序帧={skipped} "
                          f"{path.stat().st_size/2**20:.1f} MiB", flush=True)
                    report = now
                if not sub.poll(100):
                    continue
                parts = sub.recv_multipart()
                topic = parts[0]
                if topic not in (RGB, GRID):
                    continue
                obj = decode(parts)
                stamp = obj.timestamp_ns
                if not obj.map_id or stamp <= 0:
                    raise ValueError("缺少地图标识或有效时间戳")
                if map_id is None:
                    map_id = obj.map_id
                if obj.map_id != map_id:
                    raise ValueError("地图已切换，请开始新录制")
                if topic == GRID:
                    if parts[1] == last_grid:
                        continue
                    last_grid = parts[1]
                    grids += 1
                else:
                    if stamp <= last_stamp:
                        skipped += 1
                        continue
                    last_stamp, last_rgb = stamp, now
                    frames += 1
                payload = msgpack.packb(parts, use_bin_type=True)
                db.execute("INSERT INTO packets VALUES(?,?,?,?)",
                           (stamp, topic, payload, hashlib.sha256(payload).digest()))
        finally:
            db.commit()
            print(f"已保存 RGB-D={frames} 栅格={grids} 跳过={skipped} 地图={map_id}\n{path}", flush=True)
    if not frames:
        raise RuntimeError("未录到 RGB-D，不能回放")
    if not grids:
        print("警告：没有栅格，建议延长录制时间", file=sys.stderr)


def packets(db):
    for stamp, topic, payload, digest in db.execute(ORDER):
        if hashlib.sha256(payload).digest() != digest:
            raise ValueError(f"校验失败 {stamp}")
        parts = msgpack.unpackb(payload, raw=False)
        if parts[0] != topic or topic not in (RGB, GRID):
            raise ValueError("消息类型错误")
        yield stamp, parts


def verify(db):
    frames = grids = first = last = gap = 0
    map_id = None
    for stamp, parts in packets(db):
        obj = decode(parts)
        map_id = map_id or obj.map_id
        if not map_id or map_id != obj.map_id or stamp != obj.timestamp_ns or stamp <= 0:
            raise ValueError("地图或时间戳不一致")
        if parts[0] == GRID:
            grids += 1
            continue
        if stamp <= last:
            raise ValueError("RGB-D 时间戳未递增")
        if last:
            gap = max(gap, stamp - last)
        first = first or stamp
        last = stamp
        frames += 1
    if not frames:
        raise ValueError("无 RGB-D 数据")
    print(f"校验通过 地图={map_id} RGB-D={frames} 栅格={grids} "
          f"帧跨度={(last-first)/1e9:.3f}s 最大帧间隔={gap/1e6:.1f}ms", flush=True)
    if not db.execute("SELECT 1 FROM packets WHERE topic=? AND stamp<=?", (GRID, last)).fetchone():
        print("警告：没有可在最后一帧前使用的栅格", file=sys.stderr)
    return map_id, frames, last


def replay(db, args, map_id, frames, last):
    session = uuid.uuid4().hex
    with zmq.Context() as ctx, ctx.socket(zmq.REQ) as sock:
        sock.linger = 0
        sock.connect(REPLAY)

        def send(seq, topic, meta, *buffers):
            meta.update(replay_version=1, replay_sequence=seq, replay_session=session)
            sock.send_multipart([topic, msgpack.packb(meta, use_bin_type=True), *buffers])
            if not sock.poll(120000):
                raise TimeoutError(f"序号 {seq} 等待 ACK 超时，请确认接收端为 replay ack 模式")
            reply = msgpack.unpackb(sock.recv(), raw=False)
            if reply != dict(ok=True, replay_session=session, replay_sequence=seq):
                raise RuntimeError(str(reply))

        send(0, CONTROL, dict(event="start", map_id=map_id))
        grids = previous = 0
        for seq, (stamp, parts) in enumerate(packets(db), 1):
            if stamp > last:
                break
            if parts[0] == GRID:
                grids += 1
            elif args.speed:
                if previous:
                    target += (stamp - previous) / 1e9 / args.speed
                    time.sleep(max(0, target - time.monotonic()))
                else:
                    target = time.monotonic()
                previous = stamp
            send(seq, parts[0], msgpack.unpackb(parts[1], raw=False), *parts[2:])
        send(frames+grids+1, CONTROL, dict(event="end", frames=frames, grids=grids, last_frame_ns=last))
        print(f"回放完成，接收端已确认 {frames} 帧、{grids} 份栅格")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    rec = commands.add_parser("record", help="订阅 L2 数据，Ctrl+C 停止")
    rec.add_argument("--seconds", type=float, default=0, help="录制秒数，0 表示持续录制")
    rec.add_argument("--out", type=Path, default=DEFAULT)
    rec.add_argument("--config", type=Path, default=ROOT/"configs/falhv2.yaml")
    rec.add_argument("--reserve-gib", type=float, default=10)
    commands.add_parser("verify").add_argument("file", type=Path)
    play = commands.add_parser("replay", help="发送到项目专用 replay ACK 接收端")
    play.add_argument("file", type=Path)
    play.add_argument("--speed", type=float, default=1, help="倍速，0 表示按 ACK 最快播放")
    args = parser.parse_args()
    for value in vars(args).values():
        if isinstance(value, float) and (not math.isfinite(value) or value < 0):
            parser.error("参数必须为非负有限数")
    if args.cmd == "record":
        return record(args)
    with contextlib.closing(sqlite3.connect(args.file.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        info = verify(db)
        if args.cmd == "replay":
            replay(db, args, *info)


if __name__ == "__main__":
    main()
