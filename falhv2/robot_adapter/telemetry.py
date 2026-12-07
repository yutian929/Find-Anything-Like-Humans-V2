"""Lightweight L2 metadata tap; image payloads remain on the ZMQ stream."""

from __future__ import annotations

import threading
import time
import msgpack
import zmq


class AdapterTelemetry:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.latest_frame_meta: dict | None = None
        self.latest_frame_mono: float = 0.0
        self.latest_grid: dict | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="robot-metadata", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        with zmq.Context() as context, context.socket(zmq.SUB) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SUBSCRIBE, b"rgbd.pose")
            socket.setsockopt(zmq.SUBSCRIBE, b"slam.grid")
            socket.connect(self.endpoint)
            while not self._stop.is_set():
                if not socket.poll(200):
                    continue
                parts = socket.recv_multipart()
                if len(parts) < 2:
                    continue
                try:
                    meta = msgpack.unpackb(parts[1], raw=False)
                    if parts[0] == b"rgbd.pose" and meta.get("type") == "rgbd_pose":
                        self.latest_frame_meta = meta
                        self.latest_frame_mono = time.monotonic()
                    elif parts[0] == b"slam.grid" and meta.get("type") == "slam_grid":
                        self.latest_grid = {k: v for k, v in meta.items() if k != "type"}
                except (ValueError, TypeError):
                    continue
