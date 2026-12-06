"""Environment-agnostic Python client for L2 ROS2 Nav2 navigation and localization."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from .env import DEFAULT_FASTDDS_PROFILE, DEFAULT_SETUP_SCRIPTS, build_ros2_bash_cmd


NAV_RUNNER_SCRIPT = Path(__file__).resolve().parent / "nav2_action_runner.py"


class Ros2Navigator:
    """Calls /rm_app/rm_slam_nav's /navigate_to_pose action and TF localization safely from any conda env."""

    def __init__(self, ros_cfg: dict[str, Any] | None = None):
        self.cfg = ros_cfg or {}

    def _run_json(self, py_args: list[str], timeout_s: float) -> dict[str, Any]:
        cmd = build_ros2_bash_cmd(
            [str(NAV_RUNNER_SCRIPT), *py_args],
            setup_scripts=self.cfg.get("setup_scripts", DEFAULT_SETUP_SCRIPTS),
            domain_id=int(self.cfg.get("domain_id", 0)),
            localhost_only=bool(self.cfg.get("localhost_only", True)),
            rmw_implementation=str(self.cfg.get("rmw_implementation", "rmw_fastrtps_cpp")),
            fastdds_profile=self.cfg.get("fastdds_profile", DEFAULT_FASTDDS_PROFILE),
            python_executable="/usr/bin/python3",
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"ROS2 Nav2 runner failed (code {proc.returncode}): {stderr}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("ROS2 Nav2 runner produced no JSON output")
        return json.loads(lines[-1])

    def get_pose(self, timeout_s: float = 8.0) -> dict[str, Any]:
        return self._run_json(
            [
                "pose",
                "--map-frame",
                str(self.cfg.get("target_frame", "map")),
                "--base-frame",
                str(self.cfg.get("base_frame", "base_footprint")),
                "--odom-topic",
                str(self.cfg.get("odom_topic", "/odom")),
                "--action-name",
                str(self.cfg.get("nav_action", "/navigate_to_pose")),
            ],
            timeout_s=timeout_s,
        )

    def navigate_to_pose(
        self,
        x: float,
        y: float,
        yaw_rad: float,
        *,
        timeout_s: float = 90.0,
        settle_s: float = 1.5,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        args = [
            "navigate",
            "--x",
            str(float(x)),
            "--y",
            str(float(y)),
            "--yaw-rad",
            str(float(yaw_rad)),
            "--timeout-s",
            str(float(timeout_s)),
            "--settle-s",
            str(float(settle_s)),
            "--map-frame",
            str(self.cfg.get("target_frame", "map")),
            "--base-frame",
            str(self.cfg.get("base_frame", "base_footprint")),
            "--odom-topic",
            str(self.cfg.get("odom_topic", "/odom")),
            "--action-name",
            str(self.cfg.get("nav_action", "/navigate_to_pose")),
        ]
        if dry_run:
            args.append("--dry-run")
        return self._run_json(args, timeout_s=timeout_s + 15.0)
