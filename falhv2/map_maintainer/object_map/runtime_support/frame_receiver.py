"""Receive RGB-D and SLAM 2D OccupancyGrid streams over ZeroMQ."""
from __future__ import annotations

from pathlib import Path
import sys
import threading

import msgpack
import zmq

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from falhv2.robot_adapter.models import GridData
from .zmq_protocol import RGBDPoseFrame, decode_rgbd


def decode_slam_grid(parts, expected_topic: str) -> GridData:
    if len(parts) != 2:
        raise ValueError(f"Expected 2 slam_grid parts, got {len(parts)}")
    topic, payload = parts
    if topic.decode("utf-8") != expected_topic:
        raise ValueError(f"Unexpected grid topic: {topic!r}")
    meta = msgpack.unpackb(payload, raw=False)
    if meta.get("type") != "slam_grid":
        raise ValueError(f"Unsupported grid message type: {meta.get('type')!r}")
    origin = meta["origin"]
    return GridData(
        map_id=str(meta.get("map_id") or "map"),
        revision=int(meta["revision"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        resolution=float(meta["resolution"]),
        origin=(float(origin[0]), float(origin[1])),
        rows=tuple(meta["rows"]),
        content_sha256=str(meta["content_sha256"]),
        timestamp_ns=int(meta["timestamp_ns"]),
    )


class FrameReceiver:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.latest_rgbd: RGBDPoseFrame | None = None
        self.latest_grid: GridData | None = None
        self._last_popped_grid_sha: str | None = None
        self.error: Exception | None = None

    def start(self) -> None:
        self.thread = threading.Thread(
            target=self._receive, name="zmq-frame-receiver", daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def get_latest_rgbd(self, after_id: int, timeout: float = 0.5) -> RGBDPoseFrame | None:
        with self.condition:
            self.condition.wait_for(
                lambda: self.error is not None
                or self.stop_event.is_set()
                or (self.latest_rgbd is not None and self.latest_rgbd.frame_id > after_id),
                timeout=timeout,
            )
            if self.error is not None:
                raise RuntimeError("ZMQ receiver stopped") from self.error
            if self.latest_rgbd is None or self.latest_rgbd.frame_id <= after_id:
                return None
            return self.latest_rgbd

    def pop_changed_grid(self) -> GridData | None:
        with self.condition:
            if self.latest_grid is None:
                return None
            if self.latest_grid.content_sha256 == self._last_popped_grid_sha:
                return None
            self._last_popped_grid_sha = self.latest_grid.content_sha256
            return self.latest_grid

    def _receive(self) -> None:
        context = zmq.Context()
        rgb_socket = context.socket(zmq.SUB)

        rgbd_topic = str(self.cfg.get("rgbd_topic", "rgbd.pose"))
        grid_topic = str(self.cfg.get("grid_topic", "slam.grid"))

        rgb_socket.setsockopt(zmq.RCVHWM, int(self.cfg.get("receive_hwm", 8)))
        rgb_socket.setsockopt(zmq.LINGER, 0)
        rgb_socket.setsockopt(zmq.SUBSCRIBE, rgbd_topic.encode("utf-8"))
        rgb_socket.setsockopt(zmq.SUBSCRIBE, grid_topic.encode("utf-8"))
        rgb_socket.connect(str(self.cfg["rgbd_endpoint"]))

        poller = zmq.Poller()
        poller.register(rgb_socket, zmq.POLLIN)

        def accept_rgb_or_grid() -> None:
            while True:
                try:
                    parts = rgb_socket.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                if not parts:
                    continue
                try:
                    topic_str = parts[0].decode("utf-8")
                    if topic_str == rgbd_topic:
                        frame = decode_rgbd(parts, rgbd_topic)
                        with self.condition:
                            if self.latest_rgbd is None or frame.frame_id > self.latest_rgbd.frame_id:
                                self.latest_rgbd = frame
                                self.condition.notify_all()
                    elif topic_str == grid_topic:
                        grid = decode_slam_grid(parts, grid_topic)
                        with self.condition:
                            self.latest_grid = grid
                            self.condition.notify_all()
                except Exception as exc:
                    print(f"[receiver] discarded malformed message: {exc}", flush=True)

        try:
            while not self.stop_event.is_set():
                events = dict(poller.poll(20))
                if rgb_socket in events:
                    accept_rgb_or_grid()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()
        finally:
            rgb_socket.close(0)
            context.term()
