"""RealMan ROS2 implementation of the L2 contract."""

from __future__ import annotations

import math
import time
from typing import Any

from falhv2.robot_adapter.base import DEFAULT_STREAM_ENDPOINT, RobotAdapterBase


MAX_TELEMETRY_AGE_S = 2.0
DEFAULT_MAX_GRID_AGE_S = 30.0


class RealManAdapter(RobotAdapterBase):
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.max_telemetry_age_s = float(config.get("max_telemetry_age_s", MAX_TELEMETRY_AGE_S))
        ros = config.get("ros2", {})
        self.live_tf = ros.get("live_tf_pose", False)
        self.frame_limit_s = (ros["max_frame_age_ms"] / 1000 if self.live_tf else self.max_telemetry_age_s)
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

    def _frame_age_s(self) -> float | None:
        if self._receiver is None or self._receiver.latest_frame_meta is None:
            return None
        stamp_ns = self._receiver.latest_frame_meta.get("timestamp_ns")
        if not isinstance(stamp_ns, int) or stamp_ns <= 0:
            return None
        source_age_s = (time.time_ns() - stamp_ns) / 1e9
        if source_age_s < -0.1:
            return None
        return max(time.monotonic() - self._receiver.latest_frame_mono, source_age_s)

    def check_health(self) -> dict[str, Any]:
        if self._bridge is None or self._receiver is None:
            raise RuntimeError("RealMan adapter has not started")
        self._bridge.check()
        now = time.monotonic()
        frame_age_s = self._frame_age_s()
        grid_age_s = (now - self._receiver.latest_grid_mono) if self._receiver.latest_grid is not None else None
        max_grid_age_s = float(self.config.get("max_grid_age_s", DEFAULT_MAX_GRID_AGE_S))
        return {
            "bridge_running": True,
            "grid_ready": grid_age_s is not None and grid_age_s <= max_grid_age_s,
            "rgbd_ready": frame_age_s is not None and frame_age_s <= self.frame_limit_s,
            "grid_age_s": grid_age_s,
            "rgbd_age_s": frame_age_s,
        }

    def get_robot_spec(self) -> dict[str, Any]:
        return dict(self.config["robot_spec"])

    def get_camera_calibration(self) -> dict[str, Any]:
        # The head lift and joints move the camera; a fixed mounting pose is unsafe.
        if self._receiver is None or self._receiver.latest_frame_meta is None:
            raise RuntimeError("Live camera calibration unavailable: no RGB-D/TF frame")
        frame_age_s = self._frame_age_s()
        if frame_age_s is None or frame_age_s > self.frame_limit_s:
            raise RuntimeError("Live camera calibration unavailable: RGB-D/TF frame is stale")

        from falhv2.robot_adapter.models import CameraIntrinsics, CameraMount, build_planner_camera_config
        import numpy as np

        meta = self._receiver.latest_frame_meta
        intr, transform = meta.get("color_intr"), meta.get("T_base_camera")
        if self.live_tf:
            mount = self._live_transform("mount_timestamp_ns")
            if not mount.get("camera_frame") or mount["camera_frame"] != meta.get("camera_frame"):
                raise RuntimeError("Live TF camera frame does not match RGB-D")
            transform = mount.get("T_base_camera")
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

    def _live_transform(self, stamp_key: str) -> dict[str, Any]:
        meta = self._receiver.latest_live_tf if self._receiver is not None else None
        ros = self.config["ros2"]
        stamp = meta.get(stamp_key) if meta else None
        if (type(stamp) is not int or stamp <= 0
                or not -ros["max_future_ms"] <= (time.time_ns() - stamp) / 1e6 <= min(500, self.max_telemetry_age_s * 1000)
                or meta.get("frame_id") != ros.get("target_frame", "map")
                or meta.get("base_frame") != ros.get("base_frame", "base_footprint")):
            raise RuntimeError("Live TF missing, stale or inconsistent with configured frames")
        return meta

    def get_pose(self) -> dict[str, Any]:
        if self.live_tf:
            meta = self._live_transform("timestamp_ns")
        else:
            age_s = self._frame_age_s()
            if age_s is None or age_s > self.max_telemetry_age_s:
                raise RuntimeError("Live robot pose unavailable: RGB-D/TF telemetry is missing or stale")
            meta = self._receiver.latest_frame_meta
        if meta.get("T_map_base") is None:
            raise RuntimeError("Live robot pose unavailable: missing base transform")
        import numpy as np
        from falhv2.robot_adapter.models import base_xy_yaw_from_transform

        x, y, yaw_rad = base_xy_yaw_from_transform(np.asarray(meta["T_map_base"], dtype=np.float64))
        return {
            "x": float(x), "y": float(y), "yaw_rad": float(yaw_rad),
            "yaw_deg": float(math.degrees(yaw_rad)),
            "frame_id": meta["frame_id"] if self.live_tf else "map",
            "source": "live_tf" if self.live_tf else "telemetry",
            "timestamp_ns": meta["timestamp_ns"],
        }

    def get_occupancy_grid(self) -> dict[str, Any]:
        if self._receiver is None or self._receiver.latest_grid is None:
            raise RuntimeError("ROS2 /map has not published a grid yet")
        if time.monotonic() - self._receiver.latest_grid_mono > float(
            self.config.get("max_grid_age_s", DEFAULT_MAX_GRID_AGE_S)
        ):
            raise RuntimeError("Live occupancy grid unavailable: /map is stale")
        return {k: v for k, v in self._receiver.latest_grid.items() if k != "source_received_at_ns"}

    def navigate_to_pose(self, x: float, y: float, yaw_rad: float, *, timeout_s: float = 90.0,
                         settle_s: float = 1.5, dry_run: bool = False) -> dict[str, Any]:
        from falhv2.robot_adapter.ros2.navigator import Ros2Navigator
        return Ros2Navigator(self.config.get("ros2", {})).navigate_to_pose(
            x, y, yaw_rad, timeout_s=timeout_s, settle_s=settle_s, dry_run=dry_run)
