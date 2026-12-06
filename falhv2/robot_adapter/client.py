"""Robot-neutral L2 client used by mapping and capabilities."""

from __future__ import annotations

import json
from typing import Any
from urllib.request import Request, urlopen

from .base import DEFAULT_RPC_ENDPOINT, DEFAULT_STREAM_ENDPOINT, PROTOCOL_VERSION, RobotAdapterBase


class RobotAdapterClient(RobotAdapterBase):
    def __init__(self, endpoint: str = DEFAULT_RPC_ENDPOINT, timeout_s: float = 8.0):
        self.endpoint = endpoint.rstrip("/")
        self.timeout_s = timeout_s

    def _call(self, method: str, params: dict[str, Any] | None = None, timeout_s: float | None = None) -> dict[str, Any]:
        body = json.dumps({"version": PROTOCOL_VERSION, "method": method, "params": params or {}}).encode()
        req = Request(self.endpoint + "/rpc", data=body, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout_s or self.timeout_s) as response:
            result = json.load(response)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "robot adapter RPC failed"))
        return result["result"]

    def start(self) -> None:
        raise RuntimeError("RobotAdapterClient cannot start the platform; run robot.sh")

    def stop(self) -> None:
        raise RuntimeError("RobotAdapterClient cannot stop the platform; run robot.sh down")

    def health(self) -> dict[str, Any]:
        with urlopen(self.endpoint + "/health", timeout=self.timeout_s) as response:
            return json.load(response)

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

    @property
    def stream_endpoint(self) -> str:
        try:
            return str(self.health()["stream_endpoint"])
        except Exception:
            return DEFAULT_STREAM_ENDPOINT
