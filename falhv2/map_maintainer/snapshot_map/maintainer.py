"""Maintain anchor snapshots from L2 frames and the snapshot plan only."""
from __future__ import annotations

import math
import time
from typing import Any
import uuid

from falhv2.robot_adapter.models import RGBDFrame, as_rigid_transform, base_xy_yaw_from_transform
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore


class SnapshotMaintainer:
    def __init__(self, cfg: dict[str, Any], db: SnapshotMapStore, _legacy_writer: Any = None):
        self.db = db
        self.xy_tol_m = float(cfg.get("xy_tol_m", 0.10))
        self.yaw_tol_deg = float(cfg.get("yaw_tol_deg", 10.0))
        self.max_linear_speed_mps = float(cfg.get("max_linear_speed_mps", 0.05))
        self.max_angular_speed_rps = float(cfg.get("max_angular_speed_rps", 0.08))
        self.max_step_xy_m = float(cfg.get("max_step_xy_m", 0.03))
        self.max_step_yaw_deg = float(cfg.get("max_step_yaw_deg", 2.5))
        self.min_steady_frames = max(1, int(cfg.get("min_steady_frames", 2)))
        self.reload_interval_s = float(cfg.get("reload_interval_s", 1.0))
        self._last_reload_mono = -1e9
        self._views: list[dict[str, Any]] = []
        self._plan_revision: int | None = None
        self._prev_base_pose: tuple[float, float, float] | None = None
        self._steady_streak = 0

    def _maybe_reload_views(self) -> None:
        now = time.monotonic()
        if now - self._last_reload_mono < self.reload_interval_s:
            return
        self._last_reload_mono = now
        views = self.db.list_anchor_views()
        revision = int(views[0]["plan_revision"]) if views else None
        if revision != self._plan_revision:
            self._steady_streak = 0
            self._plan_revision = revision
        self._views = views

    def on_frame(self, frame: RGBDFrame) -> None:
        """Capture a planned view when the measured base pose has settled."""
        self._maybe_reload_views()
        if not self._views or frame.T_map_base is None:
            return
        try:
            bx, by, byaw = base_xy_yaw_from_transform(as_rigid_transform(frame.T_map_base, "T_map_base"))
        except ValueError:
            return
        lin_spd = float(frame.linear_speed_mps)
        ang_spd = float(frame.angular_speed_rps)
        odom_steady = lin_spd <= self.max_linear_speed_mps and ang_spd <= self.max_angular_speed_rps
        step_steady = True
        if self._prev_base_pose is not None:
            px, py, pyaw = self._prev_base_pose
            step_steady = (
                math.hypot(bx - px, by - py) <= self.max_step_xy_m
                and math.degrees(abs(math.remainder(byaw - pyaw, 2.0 * math.pi))) <= self.max_step_yaw_deg
            )
        self._prev_base_pose = (bx, by, byaw)
        self._steady_streak = self._steady_streak + 1 if odom_steady and step_steady else 0

        if self._steady_streak < self.min_steady_frames:
            return
        for view in self._views:
            si, yi = int(view["station_index"]), int(view["yaw_index"])
            dist = math.hypot(bx - float(view["position"][0]), by - float(view["position"][1]))
            dyaw = math.degrees(abs(math.remainder(byaw - float(view["yaw_rad"]), 2.0 * math.pi)))
            if dist > self.xy_tol_m or dyaw > self.yaw_tol_deg:
                continue
            try:
                result = self.db.record_snapshot(
                    si, yi, uuid.uuid4().hex, frame,
                    xy_tol_m=self.xy_tol_m, yaw_tol_deg=self.yaw_tol_deg
                )
            except ValueError:
                continue
            if result in ("first", "last"):
                view["status"] = "fresh"

    def on_frame_and_tracking(
        self, frame: RGBDFrame, _tracking_snapshot: dict[str, Any] | None,
        *, depth_m: Any = None,
    ) -> None:
        """Legacy call shape; tracking input is ignored to keep the maps independent."""
        self.on_frame(frame)
