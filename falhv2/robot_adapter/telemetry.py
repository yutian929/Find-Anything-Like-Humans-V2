"""Lightweight L2 metadata tap; image payloads remain on the ZMQ stream."""

from __future__ import annotations

from collections.abc import Sequence
import threading
import time
import msgpack
import zmq

from .stream import receive_stream_parts


class AdapterTelemetry:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.latest_frame_meta: dict | None = None
        self.latest_frame_mono: float = 0.0
        self.latest_live_tf: dict | None = None
        self.latest_grid: dict | None = None
        self.latest_grid_mono: float = 0.0
        self._grid_source_received_ns: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="robot-metadata", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _ingest(self, parts: Sequence[bytes | memoryview]) -> None:
        if len(parts) < 2:
            return
        try:
            meta = msgpack.unpackb(parts[1], raw=False)
            if not isinstance(meta, dict):
                return
            if parts[0] == b"rgbd.pose" and meta.get("type") == "rgbd_pose":
                self.latest_frame_meta = meta
                self.latest_frame_mono = time.monotonic()
            elif parts[0] == b"tf.live" and meta.get("type") == "live_tf":
                self.latest_live_tf = meta
            elif parts[0] == b"slam.grid" and meta.get("type") == "slam_grid":
                source_ns = meta.get("source_received_at_ns")
                if not isinstance(source_ns, int) or source_ns <= 0:
                    return
                # A bridge heartbeat must not make an old /map sample fresh.
                if source_ns != self._grid_source_received_ns:
                    source_age_s = (time.time_ns() - source_ns) / 1e9
                    if source_age_s < -0.1:
                        return
                    self.latest_grid_mono = time.monotonic() - max(0.0, source_age_s)
                    self._grid_source_received_ns = source_ns
                self.latest_grid = {k: v for k, v in meta.items() if k != "type"}
        except (ValueError, TypeError):
            return

    def _run(self) -> None:
        with zmq.Context() as context, context.socket(zmq.SUB) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SUBSCRIBE, b"rgbd.pose")
            socket.setsockopt(zmq.SUBSCRIBE, b"slam.grid")
            socket.setsockopt(zmq.SUBSCRIBE, b"tf.live")
            socket.connect(self.endpoint)
            while not self._stop.is_set():
                if not socket.poll(200):
                    continue
                self._ingest(receive_stream_parts(socket))
