"""Versioned, JSON-compatible contract implemented by every robot platform."""

from __future__ import annotations

from abc import ABC, abstractmethod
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

    @property
    @abstractmethod
    def stream_endpoint(self) -> str: ...
