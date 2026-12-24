"""Subprocess lifecycle manager for the L2 ROS2 RGB-D + SLAM OccupancyGrid bridge."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

from .env import DEFAULT_FASTDDS_PROFILE, DEFAULT_SETUP_SCRIPTS, build_ros2_bash_cmd


BRIDGE_NODE_SCRIPT = Path(__file__).resolve().parent / "rgbd_slam_node.py"


class Ros2BridgeProcess:
    def __init__(self, cfg: dict[str, Any], input_cfg: dict[str, Any]):
        self.cfg = cfg
        self.input_cfg = input_cfg
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        if not self.cfg.get("launch", False):
            return
        py_args = [
            str(BRIDGE_NODE_SCRIPT),
            "--endpoint",
            str(self.input_cfg["rgbd_endpoint"]),
            "--topic",
            str(self.input_cfg.get("rgbd_topic", "rgbd.pose")),
            "--grid-topic",
            str(self.input_cfg.get("grid_topic", "slam.grid")),
            "--camera-namespace",
            str(self.cfg.get("camera_namespace", "/head_cam")),
            "--map-topic",
            str(self.cfg.get("map_topic", "/map")),
            "--map-service",
            str(self.cfg.get("map_service") or ""),
            "--odom-topic",
            str(self.cfg.get("odom_topic", "/odom")),
            "--target-frame",
            str(self.cfg.get("target_frame", "map")),
            "--base-frame",
            str(self.cfg.get("base_frame", "base_footprint")),
            "--sync-slop-ms",
            str(self.cfg.get("sync_slop_ms", 15.0)),
            "--odom-slop-ms",
            str(self.cfg.get("odom_slop_ms", 100.0)),
            "--max-frame-age-ms",
            str(self.cfg.get("max_frame_age_ms", 500.0)),
            "--max-future-ms",
            str(self.cfg.get("max_future_ms", 100.0)),
            "--tf-timeout-ms",
            str(self.cfg.get("tf_timeout_ms", 150.0)),
            "--depth-scale-m",
            str(self.cfg.get("depth_scale_m", 0.001)),
        ]
        if self.cfg.get("map_manifest"):
            py_args.extend(["--map-manifest", str(self.cfg["map_manifest"])])
        if "odom_history_s" in self.cfg:
            py_args.extend(["--odom-history-s", str(self.cfg["odom_history_s"])])
        if self.cfg.get("live_tf_pose", False):
            py_args.append("--live-tf-pose")
        if self.cfg.get("low_latency_rgbd", False):
            py_args.append("--low-latency-rgbd")
        if "rgbd_preprocess" in self.cfg:
            py_args.extend(["--rgbd-preprocess", json.dumps(self.cfg["rgbd_preprocess"])])
        if self.cfg.get("map_id"):
            py_args.extend(["--map-id", str(self.cfg["map_id"])])

        cmd = build_ros2_bash_cmd(
            py_args,
            setup_scripts=self.cfg.get("setup_scripts", DEFAULT_SETUP_SCRIPTS),
            domain_id=int(self.cfg.get("domain_id", 0)),
            localhost_only=bool(self.cfg.get("localhost_only", True)),
            rmw_implementation=str(self.cfg.get("rmw_implementation", "rmw_fastrtps_cpp")),
            fastdds_profile=self.cfg.get("fastdds_profile", DEFAULT_FASTDDS_PROFILE),
        )
        # Tiny per-frame transforms do not warrant a BLAS worker pool on the L2.
        # Keep the limit local to this process, independent of model import order.
        self.process = subprocess.Popen(
            cmd, start_new_session=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )

    def check(self) -> None:
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f"ROS2 RGB-D+SLAM bridge exited unexpectedly with code {self.process.returncode}")

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
