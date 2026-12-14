"""Small in-memory L2 adapter for contract tests and offline development."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any
import threading
import time

from falhv2.robot_adapter.base import DEFAULT_STREAM_ENDPOINT, RobotAdapterBase


class MockRobotAdapter(RobotAdapterBase):
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.started = False
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None
        self._error = None

    @property
    def stream_endpoint(self) -> str:
        return str(self.config.get("stream_endpoint", DEFAULT_STREAM_ENDPOINT))

    def start(self) -> None:
        from falhv2.robot_adapter.models import GridData
        self.config.setdefault("grid", asdict(GridData.from_ros_occupancy_grid(
            data=[0] * 100, width=10, height=10, resolution=0.1,
            origin_x=0, origin_y=0, map_id="mock")))
        self._thread = threading.Thread(target=self._publish, name="mock-robot-stream", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3)
        if self._error is not None:
            raise RuntimeError(f"Mock stream could not start: {self._error}") from self._error
        self.started = True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.started = False

    def get_robot_spec(self) -> dict[str, Any]:
        return dict(self.config.get("robot_spec", {"robot": {"footprint_width_m": 0.5,
            "footprint_length_m": 0.65, "safety_margin_m": 0.08}}))

    def get_camera_calibration(self) -> dict[str, Any]:
        if "camera_calibration" in self.config:
            return dict(self.config["camera_calibration"])
        from falhv2.robot_adapter.models import CameraIntrinsics, CameraMount, build_planner_camera_config

        return build_planner_camera_config(
            CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0),
            CameraMount((0.0, 0.0, 1.0), pitch_deg=15.0),
        )

    def get_pose(self) -> dict[str, Any]:
        return dict(self.config.get("pose", {"x": 0.0, "y": 0.0, "yaw_rad": 0.0}))

    def get_occupancy_grid(self) -> dict[str, Any]:
        return dict(self.config.get("grid", {}))

    def navigate_to_pose(self, x: float, y: float, yaw_rad: float, *, timeout_s: float = 90.0,
                         settle_s: float = 1.5, dry_run: bool = False) -> dict[str, Any]:
        if not dry_run:
            self.config["pose"] = {"x": x, "y": y, "yaw_rad": yaw_rad}
        return {"status": "succeeded", "dry_run": dry_run, "x": x, "y": y, "yaw_rad": yaw_rad}

    def check_health(self) -> dict[str, Any]:
        if self._error is not None:
            raise RuntimeError(f"Mock stream failed: {self._error}")
        return {"grid_ready": self.started, "rgbd_ready": self.started}

    def _publish(self) -> None:
        import msgpack
        import numpy as np
        import zmq
        from falhv2.robot_adapter.models import CameraMount, pose_2d_to_matrix

        try:
            with zmq.Context() as context, context.socket(zmq.PUB) as publisher:
                publisher.setsockopt(zmq.LINGER, 0)
                publisher.bind(self.stream_endpoint)
                self._ready.set()
                camera = self.get_camera_calibration()
                intr = camera["camera"]
                mount = CameraMount(**camera["mount"])
                h, w = int(intr["height"]), int(intr["width"])
                rgb = np.zeros((h, w, 3), dtype=np.uint8)
                depth = np.full((h, w), 1500, dtype=np.uint16)
                grid = dict(self.get_occupancy_grid(), type="slam_grid")
                grid_bytes = msgpack.packb(grid, use_bin_type=True)
                while not self._stop.is_set():
                    pose = self.get_pose()
                    t_base = pose_2d_to_matrix(float(pose["x"]), float(pose["y"]), float(pose["yaw_rad"]))
                    t_camera = t_base @ mount.to_T_base_camera()
                    now = time.time_ns()
                    metadata = {"version": 2, "type": "rgbd_pose", "frame_id": now,
                        "timestamp_ns": now, "width": w, "height": h,
                        "color_intr": {"width": w, "height": h, "fx": intr["fx"], "fy": intr["fy"],
                                       "ppx": intr["cx"], "ppy": intr["cy"]},
                        "rgb_dtype": "uint8", "depth_dtype": "uint16", "depth_scale_m": 0.001,
                        "pose_valid": True, "T_map_camera": t_camera.tolist(),
                        "T_map_base": t_base.tolist(), "T_base_camera": mount.to_T_base_camera().tolist(),
                        "linear_speed_mps": 0.0, "angular_speed_rps": 0.0, "map_id": "mock"}
                    publisher.send_multipart([b"slam.grid", grid_bytes])
                    publisher.send_multipart([b"rgbd.pose", msgpack.packb(metadata, use_bin_type=True),
                                              rgb.tobytes(), depth.tobytes()])
                    self._stop.wait(0.5)
        except Exception as exc:
            self._error = exc
            self._ready.set()
