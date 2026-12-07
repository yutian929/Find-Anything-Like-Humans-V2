"""Fast-system maintainer for Map 2 (Anchor Snapshot Map):
1. Watches active anchor skeleton in world.sqlite3 (auto-reloads on new plan_revision).
2. Opportunistically & upon arrival captures RGB + LingBot-refined depth when base pose is within
   planned (station, yaw) tolerance AND motion is steady (anti-blur speed & frame-delta gates).
3. Propagates cross-map staleness: when Map 1 (Object Distribution Map) marks an instance absent
   or promotes a new instance inside a fresh anchor view's frustum, marks that anchor view 'stale'.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    RGBDFrame,
    as_rigid_transform,
    base_xy_yaw_from_transform,
)
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.fast_writer import MapWriter


class SnapshotMaintainer:
    def __init__(self, cfg: dict[str, Any], db: SnapshotMapStore, writer: MapWriter):
        self.enabled = bool(cfg.get("enabled", True))
        self.db = db
        self.writer = writer
        self.xy_tol_m = float(cfg.get("xy_tol_m", 0.10))
        self.yaw_tol_deg = float(cfg.get("yaw_tol_deg", 10.0))
        self.exit_xy_m = float(cfg.get("exit_xy_m", 0.25))
        self.exit_yaw_deg = float(cfg.get("exit_yaw_deg", 25.0))
        self.max_linear_speed_mps = float(cfg.get("max_linear_speed_mps", 0.05))
        self.max_angular_speed_rps = float(cfg.get("max_angular_speed_rps", 0.08))
        self.max_step_xy_m = float(cfg.get("max_step_xy_m", 0.03))
        self.max_step_yaw_deg = float(cfg.get("max_step_yaw_deg", 2.5))
        self.min_steady_frames = max(1, int(cfg.get("min_steady_frames", 2)))
        self.reload_interval_s = float(cfg.get("reload_interval_s", 1.0))
        self.frustum_half_fov_deg = float(cfg.get("frustum_half_fov_deg", 42.0))
        self.frustum_max_dist_m = float(cfg.get("frustum_max_dist_m", 3.5))
        self.frustum_min_dist_m = float(cfg.get("frustum_min_dist_m", 0.15))

        self._last_reload_mono = -1e9
        self._views: list[dict[str, Any]] = []
        self._active_visits: dict[tuple[int, int], str] = {}
        self._captured_in_visit: set[tuple[int, int, str]] = set()
        self._prev_base_pose: tuple[float, float, float] | None = None
        self._steady_streak = 0
        self._known_present: dict[int, np.ndarray] = {}
        self._known_present = {gid: np.asarray(center, dtype=np.float64)
                               for gid, center in db.objects.read_present_centers().items()}

    def _maybe_reload_views(self) -> None:
        now = time.monotonic()
        if now - self._last_reload_mono < self.reload_interval_s:
            return
        self._last_reload_mono = now
        try:
            self._views = self.db.list_anchor_views()
        except Exception:
            pass

    def _in_view_frustum(self, view: dict[str, Any], point_xyz: np.ndarray) -> bool:
        vx, vy = float(view["position"][0]), float(view["position"][1])
        vyaw = float(view["yaw_rad"])
        dx, dy = float(point_xyz[0]) - vx, float(point_xyz[1]) - vy
        dist = math.hypot(dx, dy)
        if not (self.frustum_min_dist_m <= dist <= self.frustum_max_dist_m):
            return False
        bearing = math.atan2(dy, dx)
        diff = abs(math.remainder(bearing - vyaw, 2.0 * math.pi))
        return diff <= math.radians(self.frustum_half_fov_deg)

    def on_frame_and_tracking(
        self,
        raw_frame: Any,
        refined_depth_m: np.ndarray,
        tracking_snapshot: dict[str, Any] | None,
    ) -> None:
        if not self.enabled:
            return
        self._maybe_reload_views()
        if not self._views:
            self._update_known_instances(tracking_snapshot, emit_stale=False)
            return

        # 1. Propagate Map 1 -> Map 2 staleness on instance disappearance or newly promoted objects
        if tracking_snapshot is not None:
            self._update_known_instances(tracking_snapshot, emit_stale=True)

        # 2. Check robot base pose & motion steadiness for Map 2 auto-capture
        meta = raw_frame.meta
        t_base_raw = meta.get("T_map_base")
        if t_base_raw is None:
            return
        try:
            T_base = as_rigid_transform(t_base_raw, "T_map_base")
        except ValueError:
            return
        bx, by, byaw = base_xy_yaw_from_transform(T_base)

        lin_spd = float(meta.get("linear_speed_mps", 0.0))
        ang_spd = float(meta.get("angular_speed_rps", 0.0))
        odom_steady = (lin_spd <= self.max_linear_speed_mps) and (ang_spd <= self.max_angular_speed_rps)

        step_steady = True
        if self._prev_base_pose is not None:
            px, py, pyaw = self._prev_base_pose
            step_xy = math.hypot(bx - px, by - py)
            step_yaw = math.degrees(abs(math.remainder(byaw - pyaw, 2.0 * math.pi)))
            step_steady = (step_xy <= self.max_step_xy_m) and (step_yaw <= self.max_step_yaw_deg)
        self._prev_base_pose = (bx, by, byaw)

        if odom_steady and step_steady:
            self._steady_streak += 1
        else:
            self._steady_streak = 0

        # Update dwell visit_ids (clear hysteresis exit first)
        for key in list(self._active_visits.keys()):
            v = next((item for item in self._views if (item["station_index"], item["yaw_index"]) == key), None)
            if v is None:
                self._active_visits.pop(key, None)
                continue
            dist = math.hypot(bx - float(v["position"][0]), by - float(v["position"][1]))
            dyaw = math.degrees(abs(math.remainder(byaw - float(v["yaw_rad"]), 2.0 * math.pi)))
            if dist > self.exit_xy_m or dyaw > self.exit_yaw_deg:
                vid = self._active_visits.pop(key)
                self._captured_in_visit.discard((key[0], key[1], vid))

        if self._steady_streak < self.min_steady_frames:
            return

        # Check all views within capture tolerance
        intr_meta = meta["color_intr"]
        intrinsics = CameraIntrinsics(
            width=int(intr_meta["width"]),
            height=int(intr_meta["height"]),
            fx=float(intr_meta["fx"]),
            fy=float(intr_meta["fy"]),
            cx=float(intr_meta["ppx"]),
            cy=float(intr_meta["ppy"]),
        )

        for v in self._views:
            si, yi = int(v["station_index"]), int(v["yaw_index"])
            key = (si, yi)
            dist = math.hypot(bx - float(v["position"][0]), by - float(v["position"][1]))
            dyaw = math.degrees(abs(math.remainder(byaw - float(v["yaw_rad"]), 2.0 * math.pi)))
            if dist > self.xy_tol_m or dyaw > self.yaw_tol_deg:
                continue

            # If view became stale while robot is still parked here, mint a new visit_id so it refreshes
            if v["status"] == "stale" and key in self._active_visits:
                old_vid = self._active_visits[key]
                if (si, yi, old_vid) in self._captured_in_visit:
                    self._captured_in_visit.discard((si, yi, old_vid))
                    self._active_visits[key] = uuid.uuid4().hex

            visit_id = self._active_visits.setdefault(key, uuid.uuid4().hex)
            if (si, yi, visit_id) in self._captured_in_visit:
                continue

            snap_frame = RGBDFrame(
                frame_id=int(raw_frame.frame_id),
                timestamp_ns=int(raw_frame.timestamp_ns),
                rgb=raw_frame.rgb.copy(),
                depth_m=np.asarray(refined_depth_m, dtype=np.float32).copy(),
                intrinsics=intrinsics,
                T_map_camera=raw_frame.T_map_camera.astype(np.float64),
                T_map_base=T_base,
                map_id=meta.get("map_id"),
                camera_frame=str(meta.get("camera_frame", "head_cam_color_optical_frame")),
                clock_domain="unix",
                linear_speed_mps=lin_spd,
                angular_speed_rps=ang_spd,
            )
            self._captured_in_visit.add((si, yi, visit_id))
            v["status"] = "fresh"
            self.writer.enqueue_snapshot(
                si, yi, visit_id, snap_frame, xy_tol_m=self.xy_tol_m, yaw_tol_deg=self.yaw_tol_deg
            )

    def _update_known_instances(self, tracking_snapshot: dict[str, Any] | None, *, emit_stale: bool) -> None:
        if tracking_snapshot is None:
            return
        current_present: dict[int, np.ndarray] = {}
        absent_ids: set[int] = set(int(x) for x in tracking_snapshot.get("deleted_global_ids", ()))

        for inst in tracking_snapshot.get("globals", ()):
            gid = int(inst["id"])
            state = str(inst.get("state", "present"))
            corners = np.asarray(inst["corners"], dtype=np.float64)
            center = 0.5 * (corners.min(axis=0) + corners.max(axis=0))
            if state == "present":
                current_present[gid] = center
            elif state == "absent":
                absent_ids.add(gid)

        # Any previously present instance that is no longer present and marked absent/deleted
        disappeared = (set(self._known_present.keys()) & absent_ids)
        newly_appeared = set(current_present.keys()) - set(self._known_present.keys())

        if emit_stale and (disappeared or newly_appeared):
            stale_marks: list[tuple[int, int, str]] = []
            for v in self._views:
                if v["status"] != "fresh":
                    continue
                si, yi = int(v["station_index"]), int(v["yaw_index"])
                expected = set(v.get("expected_object_ids", ()))
                reason = None
                for gid in sorted(disappeared):
                    center = self._known_present[gid]
                    if f"global-{gid}" in expected or self._in_view_frustum(v, center):
                        reason = f"instance_absent:global-{gid}"
                        break
                if reason is None:
                    for gid in sorted(newly_appeared):
                        center = current_present[gid]
                        if self._in_view_frustum(v, center):
                            reason = f"new_instance:global-{gid}"
                            break
                if reason is not None:
                    v["status"] = "stale"
                    stale_marks.append((si, yi, reason))
            if stale_marks:
                self.writer.enqueue_stale_marks(stale_marks)

        self._known_present = current_present
