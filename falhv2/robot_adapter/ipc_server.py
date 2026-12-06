"""Loopback HTTP control plane for any RobotAdapterBase implementation."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from .base import PROTOCOL_VERSION, RobotAdapterBase


ALLOWED_METHODS = frozenset({"get_robot_spec", "get_camera_calibration", "get_pose",
                             "get_occupancy_grid", "navigate_to_pose"})


def serve(adapter: RobotAdapterBase, host: str = "127.0.0.1", port: int = 18760) -> None:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Robot control RPC must bind to loopback")

    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._json(404, {"error": "not found"})
                return
            try:
                details = adapter.check_health() if hasattr(adapter, "check_health") else {}
                self._json(200, {"ok": True, "protocol_version": PROTOCOL_VERSION,
                                 "stream_endpoint": adapter.stream_endpoint, **details})
            except Exception as exc:
                self._json(503, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            if self.path != "/rpc":
                self._json(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 65536:
                    raise ValueError("RPC payload size out of range")
                request = json.loads(self.rfile.read(size))
                if request.get("version") != PROTOCOL_VERSION:
                    raise ValueError("unsupported adapter protocol version")
                method = request.get("method")
                if method not in ALLOWED_METHODS:
                    raise ValueError("unknown robot adapter method")
                params = request.get("params") or {}
                if not isinstance(params, dict):
                    raise ValueError("params must be an object")
                result = getattr(adapter, method)(**params)
                self._json(200, {"ok": True, "result": result})
            except (ValueError, TypeError) as exc:
                self._json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._json(503, {"ok": False, "error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    adapter.start()
    try:
        with ThreadingHTTPServer((host, port), Handler) as server:
            server.serve_forever(poll_interval=0.25)
    finally:
        adapter.stop()
