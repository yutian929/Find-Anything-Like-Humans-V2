"""Local ZeroMQ request/reply control plane for robot adapters."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import msgpack
import zmq

from .base import DEFAULT_RPC_ENDPOINT, PROTOCOL_VERSION, RobotAdapterBase


ALLOWED_METHODS = frozenset({"get_robot_spec", "get_camera_calibration", "get_pose",
                             "get_occupancy_grid", "navigate_to_pose", "move_relative"})
MAX_REQUEST_BYTES = 65536


def _dispatch(adapter: RobotAdapterBase, payload: bytes) -> dict[str, Any]:
    try:
        if len(payload) > MAX_REQUEST_BYTES:
            raise ValueError("adapter request exceeds 64 KiB")
        request = msgpack.unpackb(payload, raw=False)
        if not isinstance(request, dict):
            raise ValueError("adapter request must be an object")
        if request.get("version") != PROTOCOL_VERSION:
            raise ValueError("unsupported adapter protocol version")
        method = request.get("method")
        if method == "health":
            details = adapter.check_health() if hasattr(adapter, "check_health") else {}
            result = {"protocol_version": PROTOCOL_VERSION,
                      "stream_endpoint": adapter.stream_endpoint, **details}
        elif method in ALLOWED_METHODS:
            params = request.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("params must be an object")
            result = getattr(adapter, method)(**params)
        else:
            raise ValueError("unknown robot adapter method")
        return {"ok": True, "result": result}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def serve(adapter: RobotAdapterBase, endpoint: str = DEFAULT_RPC_ENDPOINT) -> None:
    if not endpoint.startswith("ipc://"):
        raise ValueError("Robot control endpoint must use local ipc:// transport")
    adapter.start()
    try:
        with zmq.Context() as context, context.socket(zmq.ROUTER) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.MAXMSGSIZE, MAX_REQUEST_BYTES)
            socket.bind(endpoint)
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="robot-rpc") as pool:
                pending: dict[Future, list[bytes]] = {}
                while True:
                    if socket.poll(50):
                        parts = socket.recv_multipart()
                        if len(parts) == 3 and parts[1] == b"":
                            pending[pool.submit(_dispatch, adapter, parts[2])] = parts[:2]
                    for future, address in list(pending.items()):
                        if future.done():
                            socket.send_multipart([*address, msgpack.packb(future.result(), use_bin_type=True)])
                            del pending[future]
    finally:
        adapter.stop()
