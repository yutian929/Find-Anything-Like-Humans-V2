"""RealMan ROS2 implementation of the L2 contract."""

from __future__ import annotations

import math
import time
from typing import Any

from falhv2.robot_adapter.base import DEFAULT_STREAM_ENDPOINT, RobotAdapterBase


MAX_TELEMETRY_AGE_S = 2.0


class RealManAdapter(RobotAdapterBase):
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self._bridge = None
        self._receiver = None

    @property
    def stream_endpoint(self) -> str:
        return str(self.config.get("stream_endpoint", DEFAULT_STREAM_ENDPOINT))

    def start(self) -> None:
        # Keep ROS2 imports inside the concrete adapter so L3/L4 never import them.
        from falhv2.robot_adapter.ros2.bridge_process import Ros2BridgeProcess
        from falhv2.robot_adapter.telemetry import AdapterTelemetry

        stream = {
            "rgbd_endpoint": self.stream_endpoint,
            "rgbd_topic": "rgbd.pose",
            "grid_topic": "slam.grid",
            "mask_endpoint": self.config.get("mask_endpoint", "ipc:///tmp/nvblox_dynamic_mask.ipc"),
        }
        ros = dict(self.config.get("ros2", {}))
        ros["launch"] = True
        self._receiver = AdapterTelemetry(self.stream_endpoint)
        self._receiver.start()
        self._bridge = Ros2BridgeProcess(ros, stream)
        self._bridge.start()

    def stop(self) -> None:
        if self._bridge is not None:
            self._bridge.stop()
        if self._receiver is not None:
            self._receiver.close()

    def check_health(self) -> dict[str, Any]:
        if self._bridge is None or self._receiver is None:
            raise RuntimeError("RealMan adapter has not started")
        self._bridge.check()
        return {
            "bridge_running": True,
            "grid_ready": self._receiver.latest_grid is not None,
            "rgbd_ready": self._receiver.latest_frame_meta is not None,
        }

    def get_robot_spec(self) -> dict[str, Any]:
        return dict(self.config["robot_spec"])

    def get_camera_calibration(self) -> dict[str, Any]:
        # The head lift and joints move the camera; a fixed mounting pose is unsafe.
        if self._receiver is None or self._receiver.latest_frame_meta is None:
            raise RuntimeError("Live camera calibration unavailable: no RGB-D/TF frame")
        if time.monotonic() - self._receiver.latest_frame_mono > MAX_TELEMETRY_AGE_S:
            raise RuntimeError("Live camera calibration unavailable: RGB-D/TF frame is stale")

        from falhv2.robot_adapter.models import CameraIntrinsics, CameraMount, build_planner_camera_config
        import numpy as np

        meta = self._receiver.latest_frame_meta
        intr, transform = meta.get("color_intr"), meta.get("T_base_camera")
        if intr is None or transform is None:
            raise RuntimeError("Live camera calibration unavailable: CameraInfo or camera TF is missing")
        ci = CameraIntrinsics(
            width=int(intr["width"]),
            height=int(intr["height"]),
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["ppx"]),
            cy=float(intr["ppy"]),
        )
        return build_planner_camera_config(ci, CameraMount.from_T_base_camera(np.asarray(transform)))

    def get_pose(self) -> dict[str, Any]:
        # Serve live pose directly from ZMQ telemetry (<1ms) when fresh; fall back to ROS2 TF probe only if stale.
        if self._receiver is not None and self._receiver.latest_frame_meta is not None:
            age_s = time.monotonic() - self._receiver.latest_frame_mono
            t_map_base = self._receiver.latest_frame_meta.get("T_map_base")
            if age_s <= MAX_TELEMETRY_AGE_S and t_map_base is not None:
                import numpy as np
                from falhv2.robot_adapter.models import base_xy_yaw_from_transform

                x, y, yaw_rad = base_xy_yaw_from_transform(np.asarray(t_map_base, dtype=np.float64))
                return {
                    "x": float(x),
                    "y": float(y),
                    "yaw_rad": float(yaw_rad),
                    "yaw_deg": float(math.degrees(yaw_rad)),
                    "frame_id": "map",
                    "source": "telemetry",
                    "timestamp_ns": self._receiver.latest_frame_meta.get("timestamp_ns"),
                }
        from falhv2.robot_adapter.ros2.navigator import Ros2Navigator
        return Ros2Navigator(self.config.get("ros2", {})).get_pose()

    def get_occupancy_grid(self) -> dict[str, Any]:
        if self._receiver is None or self._receiver.latest_grid is None:
            raise RuntimeError("ROS2 /map has not published a grid yet")
        return dict(self._receiver.latest_grid)

    def navigate_to_pose(self, x: float, y: float, yaw_rad: float, *, timeout_s: float = 90.0,
                         settle_s: float = 1.5, dry_run: bool = False) -> dict[str, Any]:
        from falhv2.robot_adapter.ros2.navigator import Ros2Navigator
        return Ros2Navigator(self.config.get("ros2", {})).navigate_to_pose(
            x, y, yaw_rad, timeout_s=timeout_s, settle_s=settle_s, dry_run=dry_run)
