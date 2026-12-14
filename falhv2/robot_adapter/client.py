"""Robot-neutral ZeroMQ client used by mapping and capabilities."""

from __future__ import annotations

from typing import Any

import msgpack
import zmq

from .base import DEFAULT_RPC_ENDPOINT, PROTOCOL_VERSION, RobotAdapterBase


class RobotAdapterClient(RobotAdapterBase):
    def __init__(self, endpoint: str = DEFAULT_RPC_ENDPOINT, timeout_s: float = 8.0):
        if not endpoint.startswith("ipc://"):
            raise ValueError("Robot control endpoint must use local ipc:// transport")
        self.endpoint = endpoint
        self.timeout_s = timeout_s

    def _call(self, method: str, params: dict[str, Any] | None = None, timeout_s: float | None = None) -> dict[str, Any]:
        body = msgpack.packb({"version": PROTOCOL_VERSION, "method": method,
                              "params": params or {}}, use_bin_type=True)
        with zmq.Context.instance().socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.connect(self.endpoint)
            socket.send(body)
            if not socket.poll(max(1, int(1000 * (timeout_s if timeout_s is not None else self.timeout_s)))):
                raise TimeoutError(f"Robot adapter did not respond at {self.endpoint}")
            response = msgpack.unpackb(socket.recv(), raw=False)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "robot adapter request failed"))
        return response["result"]

    def start(self) -> None:
        raise RuntimeError("RobotAdapterClient cannot start the platform; run robot.sh")

    def stop(self) -> None:
        raise RuntimeError("RobotAdapterClient cannot stop the platform; run robot.sh down")

    def health(self, timeout_s: float | None = None) -> dict[str, Any]:
        return self._call("health", timeout_s=timeout_s)

    def get_robot_spec(self) -> dict[str, Any]:
        return self._call("get_robot_spec")

    def get_camera_calibration(self) -> dict[str, Any]:
        return self._call("get_camera_calibration")

    def get_pose(self) -> dict[str, Any]:
        return self._call("get_pose")

    def get_occupancy_grid(self) -> dict[str, Any]:
        return self._call("get_occupancy_grid")

    def navigate_to_pose(self, x: float, y: float, yaw_rad: float, *, timeout_s: float = 90.0,
                         settle_s: float = 1.5, dry_run: bool = False) -> dict[str, Any]:
        return self._call("navigate_to_pose", dict(x=x, y=y, yaw_rad=yaw_rad,
            timeout_s=timeout_s, settle_s=settle_s, dry_run=dry_run), timeout_s=timeout_s + 20)

    def move_relative(self, *, forward_m: float = 0.0, lateral_m: float = 0.0,
                      dyaw_rad: float = 0.0, timeout_s: float = 30.0,
                      settle_s: float = 1.0, dry_run: bool = False) -> dict[str, Any]:
        return self._call("move_relative", dict(forward_m=forward_m, lateral_m=lateral_m,
            dyaw_rad=dyaw_rad, timeout_s=timeout_s, settle_s=settle_s, dry_run=dry_run),
            timeout_s=timeout_s + 15)

    @property
    def stream_endpoint(self) -> str:
        return str(self.health()["stream_endpoint"])
