"""Versioned, JSON-compatible contract implemented by every robot platform."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any


PROTOCOL_VERSION = 2
DEFAULT_STREAM_ENDPOINT = "ipc:///tmp/falhv2_robot_stream.ipc"
DEFAULT_RPC_ENDPOINT = "ipc:///tmp/falhv2_robot_rpc.ipc"


class RobotAdapterBase(ABC):
    """Own the platform lifecycle and expose only robot-neutral capabilities.

    RGB-D and grid frames use the documented ZMQ topic wire format; control
    calls use a local ZeroMQ request/reply socket. Methods return msgpack-safe dictionaries.
    """

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def get_robot_spec(self) -> dict[str, Any]: ...

    @abstractmethod
    def get_camera_calibration(self) -> dict[str, Any]: ...

    @abstractmethod
    def get_pose(self) -> dict[str, Any]: ...

    @abstractmethod
    def get_occupancy_grid(self) -> dict[str, Any]: ...

    @abstractmethod
    def navigate_to_pose(
        self, x: float, y: float, yaw_rad: float, *, timeout_s: float = 90.0,
        settle_s: float = 1.5, dry_run: bool = False,
    ) -> dict[str, Any]: ...

    def move_relative(
        self,
        *,
        forward_m: float = 0.0,
        lateral_m: float = 0.0,
        dyaw_rad: float = 0.0,
        timeout_s: float = 30.0,
        settle_s: float = 1.0,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Execute a bounded relative base step in the robot's local FLU frame."""
        fwd = float(forward_m)
        lat = float(lateral_m)
        dyaw = float(dyaw_rad)
        if not all(math.isfinite(v) for v in (fwd, lat, dyaw)):
            raise ValueError("Relative step deltas must be finite numbers")
        if math.hypot(fwd, lat) > 1.0 + 1e-9 or abs(dyaw) > math.pi + 1e-9:
            raise ValueError("Relative step exceeds safety bounds (max 1.0 m translation, 180 deg rotation)")
        pose = self.get_pose()
        sx, sy, syaw = float(pose["x"]), float(pose["y"]), float(pose["yaw_rad"])
        tx = sx + math.cos(syaw) * fwd - math.sin(syaw) * lat
        ty = sy + math.sin(syaw) * fwd + math.cos(syaw) * lat
        tyaw = math.remainder(syaw + dyaw, 2.0 * math.pi)
        res = self.navigate_to_pose(
            tx, ty, tyaw, timeout_s=timeout_s, settle_s=settle_s, dry_run=dry_run
        )
        return {
            **res,
            "start_pose": {"x": sx, "y": sy, "yaw_rad": syaw},
            "target_pose": {"x": tx, "y": ty, "yaw_rad": tyaw},
            "delta": {"forward_m": fwd, "lateral_m": lat, "dyaw_rad": dyaw},
        }

    @property
    @abstractmethod
    def stream_endpoint(self) -> str: ...
