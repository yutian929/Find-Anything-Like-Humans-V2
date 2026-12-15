"""Maintain anchor snapshots from L2 frames and the snapshot plan only."""
from __future__ import annotations

import math
from typing import Any
import uuid

from falhv2.robot_adapter.models import RGBDFrame, base_xy_yaw_from_transform
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore


class SnapshotMaintainer:
    def __init__(self, cfg: dict[str, Any], db: SnapshotMapStore, _legacy_writer: Any = None):
        self.db = db
        self.xy_tol_m = float(cfg.get("xy_tol_m", 0.10))
        self.yaw_tol_deg = float(cfg.get("yaw_tol_deg", 10.0))
        self._views: list[dict[str, Any]] = []
        self._plan_token: tuple[int, int, int] | None = None
        self._plan_loaded = False

    def _maybe_reload_views(self) -> None:
        token = self.db.anchor_plan_change_token()
        if self._plan_loaded and token == self._plan_token:
            return
        self._views = self.db.list_anchor_views()
        self._plan_token = token
        self._plan_loaded = True

    def has_views(self) -> bool:
        """Check for newly published plans even while capture is idle."""
        self._maybe_reload_views()
        return bool(self._views)

    def on_frame(self, frame: RGBDFrame) -> None:
        """Capture a planned view whenever the measured base pose matches."""
        if not self.has_views() or frame.T_map_base is None:
            return
        try:
            bx, by, byaw = base_xy_yaw_from_transform(frame.T_map_base)
        except ValueError:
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
