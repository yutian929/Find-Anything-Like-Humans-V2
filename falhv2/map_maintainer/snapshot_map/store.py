"""SQLite persistence for anchor plans and snapshots."""
from __future__ import annotations

from collections import deque
from contextlib import closing, contextmanager
from dataclasses import replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Sequence
import uuid

import cv2
import numpy as np

from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    GridData,
    RGBDFrame,
    as_rigid_transform,
    base_xy_yaw_from_transform,
)

from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.storage.sqlite_common import (
    VALID_VIEW_STATUSES, _DDL, _link_or_copy, _calibration_compatible,
)


class SnapshotMapStore:

    def __init__(self, objects: ObjectMapStore, snapshot_db_path: str | Path,
                 snapshots_dir: str | Path | None = None):
        self.objects = objects
        self.snapshot_path = Path(snapshot_db_path).expanduser().resolve()
        self.plan_change_path = self.snapshot_path.with_name(self.snapshot_path.name + ".plan-changed")
        self.snapshots_dir = (Path(snapshots_dir).expanduser().resolve()
                              if snapshots_dir is not None else self.snapshot_path.parent / "snapshots")

    def anchor_plan_change_token(self) -> tuple[int, int, int] | None:
        """Check the plan marker without opening snapshot.db."""
        try:
            stat = self.plan_change_path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns

    def _signal_anchor_plan_change(self) -> None:
        """Atomically notify other processes after an anchor-plan transaction commits."""
        self.plan_change_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.plan_change_path.with_name(
            self.plan_change_path.name + "." + uuid.uuid4().hex + ".tmp"
        )
        try:
            temporary.write_text(uuid.uuid4().hex, encoding="ascii")
            os.replace(temporary, self.plan_change_path)
        finally:
            temporary.unlink(missing_ok=True)


    def _connect_rw(self, timeout: float = 10.0) -> sqlite3.Connection:
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.snapshot_path), timeout=timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower()
        if mode != "wal":
            conn.close()
            raise RuntimeError(f"Could not enable WAL mode on {self.snapshot_path} (got {mode})")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        return conn


    def _connect_ro(self, timeout: float = 5.0) -> sqlite3.Connection:
        if not self.snapshot_path.is_file():
            raise FileNotFoundError(f"Snapshot database does not exist yet: {self.snapshot_path}")
        conn = sqlite3.connect(self.snapshot_path.as_uri() + "?mode=ro", uri=True,
                               timeout=timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        return conn


    def ensure_initialized(self, session_id: str | None = None, map_id: str | None = None) -> None:
        now = time.time_ns()
        sid = session_id or uuid.uuid4().hex
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _DDL.split(";"):
                    statement = stmt.strip()
                    if statement:
                        conn.execute(statement)
                conn.execute("""CREATE TABLE IF NOT EXISTS snapshot_control
                    (id INTEGER PRIMARY KEY CHECK (id=1), grid_sha256 TEXT)""")
                conn.execute("INSERT OR IGNORE INTO snapshot_control (id) VALUES (1)")
                conn.execute("""INSERT OR IGNORE INTO snapshot_meta
                    (id, session_id, map_id, coordinate_frame, revision, committed_at_ns)
                    VALUES (1, ?, ?, 'map', 0, ?)""", (sid, map_id, now))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise


    def reset_snapshots(self) -> dict[str, Any]:
        """Explicitly clear anchor plans and snapshot records in snapshot.db."""
        self.ensure_initialized()
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                views = conn.execute("DELETE FROM anchor_views").rowcount
                snaps = conn.execute("DELETE FROM snapshots").rowcount
                conn.execute("DELETE FROM anchor_plan_meta")
                conn.execute("DELETE FROM snapshot_control")
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        self._signal_anchor_plan_change()
        return {
            "cleared_anchor_views": int(views or 0),
            "cleared_snapshots": int(snaps or 0),
            "snapshot_db": str(self.snapshot_path),
        }

    def publish_anchor_plan(
        self,
        plan_result: dict[str, Any],
        *,
        grid_revision_used: int,
        object_revision_used: int,
        map_id: str | None = None,
        inherit_xy_tol_m: float = 0.05,
        inherit_yaw_tol_deg: float = 3.0,
    ) -> dict[str, Any]:
        """Publish a new anchor skeleton into SQLite, inheriting snapshots at unchanged poses."""
        self.ensure_initialized(map_id=map_id)
        plan_text = json.dumps(plan_result, ensure_ascii=False, sort_keys=True)
        plan_sha = hashlib.sha256(plan_text.encode("utf-8")).hexdigest()
        now = time.time_ns()
        grid_sha = plan_result.get("grid_sha256")

        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                meta = conn.execute("SELECT revision AS plan_revision, map_id FROM snapshot_meta WHERE id = 1").fetchone()
                new_rev = int(meta["plan_revision"]) + 1
                effective_map_id = map_id or meta["map_id"]

                old_plan = conn.execute("SELECT map_id, plan_json FROM anchor_plan_meta WHERE id=1").fetchone()
                previous_result = json.loads(old_plan["plan_json"]) if old_plan else {}
                can_inherit = (old_plan is not None and old_plan["map_id"] == effective_map_id
                    and (previous_result.get("grid_sha256") or previous_result.get("map_sha256")) ==
                        (plan_result.get("grid_sha256") or plan_result.get("map_sha256"))
                    and _calibration_compatible(previous_result.get("camera_config"), plan_result.get("camera_config"))
                    and previous_result.get("robot_sha256") == plan_result.get("robot_sha256"))
                old_views = conn.execute("SELECT * FROM anchor_views").fetchall() if can_inherit else []
                old_snaps = conn.execute("SELECT * FROM snapshots").fetchall()
                snaps_by_key: dict[tuple[int, int], list[sqlite3.Row]] = {}
                for s in old_snaps:
                    snaps_by_key.setdefault((int(s["station_index"]), int(s["yaw_index"])), []).append(s)

                new_view_rows = []
                new_snap_rows = []
                inherited_count = 0

                for anchor in plan_result.get("anchors", ()):
                    si = int(anchor["station_index"])
                    reg_id = int(anchor.get("region_id", 0))
                    px, py = float(anchor["position"][0]), float(anchor["position"][1])
                    for obs in anchor.get("observations", ()):
                        yi = int(obs["yaw_index"])
                        yaw = float(obs["yaw_rad"])
                        expected_json = json.dumps(list(obs.get("object_ids", ())))

                        # Try inheriting from a matching old view that already captured snapshots
                        matched_old = None
                        for ov in old_views:
                            if ov["status"] == "unvisited":
                                continue
                            dist = math.hypot(px - float(ov["pos_x"]), py - float(ov["pos_y"]))
                            dyaw = abs(math.remainder(yaw - float(ov["yaw_rad"]), 2.0 * math.pi))
                            if dist <= inherit_xy_tol_m and dyaw <= math.radians(inherit_yaw_tol_deg):
                                matched_old = ov
                                break

                        if matched_old is not None:
                            old_key = (int(matched_old["station_index"]), int(matched_old["yaw_index"]))
                            status = str(matched_old["status"])
                            stale_reason = matched_old["stale_reason"]
                            # Check if expected objects changed -> mark stale so robot refreshes if needed
                            if expected_json != matched_old["expected_object_ids_json"] and status == "fresh":
                                status = "stale"
                                stale_reason = "plan_expected_objects_changed"
                            for s in snaps_by_key.get(old_key, ()):
                                slot = str(s["slot"])
                                rel_dir = Path(f"plan_r{new_rev:04d}") / f"station_{si:04d}" / f"yaw_{yi:03d}" / f"{slot}_inherited"
                                dst_dir = self.snapshots_dir / rel_dir
                                src_rgb = self.snapshots_dir / str(s["rgb_relpath"])
                                src_depth = self.snapshots_dir / str(s["depth_relpath"])
                                if src_rgb.is_file() and src_depth.is_file():
                                    _link_or_copy(src_rgb, dst_dir / "rgb.png")
                                    _link_or_copy(src_depth, dst_dir / "depth_m.npy")
                                    new_snap_rows.append(
                                        (
                                            si, yi, slot, new_rev, s["visit_id"], int(s["frame_id"]),
                                            int(s["timestamp_ns"]), s["clock_domain"], int(s["simulated"]),
                                            str(rel_dir / "rgb.png"), str(rel_dir / "depth_m.npy"),
                                            s["intrinsics_json"], s["T_map_camera_json"], s["T_map_base_json"],
                                            s["rgb_sha256"],
                                        )
                                    )
                            if any(r[0] == si and r[1] == yi for r in new_snap_rows):
                                inherited_count += 1
                                new_view_rows.append(
                                    (
                                        si, yi, new_rev, reg_id, px, py, yaw, expected_json,
                                        status, stale_reason, matched_old["first_visit_id"],
                                        matched_old["last_visit_id"], matched_old["last_captured_ns"], now,
                                    )
                                )
                                continue

                        new_view_rows.append(
                            (
                                si, yi, new_rev, reg_id, px, py, yaw, expected_json,
                                "unvisited", None, None, None, None, now,
                            )
                        )

                conn.execute("DELETE FROM anchor_plan_meta")
                conn.execute(
                    """INSERT INTO anchor_plan_meta
                       (id, plan_revision, map_id, plan_sha256, grid_revision_used, object_revision_used,
                        anchor_count, photo_count, covered_object_ids_json, uncovered_object_ids_json,
                        plan_json, created_at_ns)
                       VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        new_rev,
                        effective_map_id,
                        plan_sha,
                        int(grid_revision_used),
                        int(object_revision_used),
                        int(plan_result.get("anchor_count", 0)),
                        int(plan_result.get("photo_count", 0)),
                        json.dumps(list(plan_result.get("covered_object_ids", ()))),
                        json.dumps(list(plan_result.get("uncovered_object_ids", ()))),
                        plan_text,
                        now,
                    ),
                )
                conn.execute("DELETE FROM snapshots")
                conn.execute("DELETE FROM anchor_views")
                if new_view_rows:
                    conn.executemany(
                        """INSERT INTO anchor_views
                           (station_index, yaw_index, plan_revision, region_id, pos_x, pos_y, yaw_rad,
                            expected_object_ids_json, status, stale_reason, first_visit_id, last_visit_id,
                            last_captured_ns, updated_at_ns)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        new_view_rows,
                    )
                if new_snap_rows:
                    conn.executemany(
                        """INSERT INTO snapshots
                           (station_index, yaw_index, slot, plan_revision, visit_id, frame_id, timestamp_ns,
                            clock_domain, simulated, rgb_relpath, depth_relpath, intrinsics_json,
                            T_map_camera_json, T_map_base_json, rgb_sha256)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        new_snap_rows,
                    )
                conn.execute("UPDATE snapshot_meta SET revision=?, map_id=?, committed_at_ns=? WHERE id=1",
                             (new_rev, effective_map_id, now))
                conn.execute("UPDATE snapshot_control SET grid_sha256=? WHERE id=1",
                             (grid_sha,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self._signal_anchor_plan_change()
        # Best-effort cleanup of old plan_r* directories outside DB transaction
        for child in self.snapshots_dir.glob("plan_r*"):
            # Another publisher may already be writing a newer generation.
            suffix = child.name.removeprefix("plan_r")
            if suffix.isdigit() and int(suffix) < new_rev:
                shutil.rmtree(child, ignore_errors=True)

        return {
            "plan_revision": new_rev,
            "plan_sha256": plan_sha,
            "anchor_count": int(plan_result.get("anchor_count", 0)),
            "photo_count": int(plan_result.get("photo_count", 0)),
            "inherited_views": inherited_count,
        }

    @staticmethod
    def _validated_frame(frame: RGBDFrame) -> RGBDFrame:
        if frame.T_map_base is None:
            raise ValueError("RGBDFrame requires T_map_base to record an anchor snapshot")
        T_base = as_rigid_transform(frame.T_map_base, "T_map_base")
        T_cam = as_rigid_transform(frame.T_map_camera, "T_map_camera")

        rgb = np.asarray(frame.rgb, dtype=np.uint8)
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        h, w = int(frame.intrinsics.height), int(frame.intrinsics.width)
        if rgb.shape != (h, w, 3) or depth.shape != (h, w):
            raise ValueError(f"Frame array shape mismatch against intrinsics {w}x{h}")
        if not np.any(np.isfinite(depth) & (depth > 0.0)):
            raise ValueError("Depth image contains no positive finite values")
        return replace(frame, rgb=rgb, depth_m=depth, T_map_base=T_base, T_map_camera=T_cam)

    def record_manual_snapshot(
        self, frame: RGBDFrame, grid: dict[str, Any], *,
        radius_m: float = 0.25, yaw_tol_deg: float = 10.0,
        new_station: bool = False, station: int | None = None, dry_run: bool = False,
    ) -> dict[str, Any]:
        """Save a real exposure, keeping its measured transforms even when grouped."""
        from .manual import append_view, match_pose, read_plan, validate_options

        validate_options(radius_m, yaw_tol_deg, new_station, station)
        if not grid or not grid.get("map_id") or not grid.get("content_sha256") or "revision" not in grid:
            raise ValueError("Live grid or map identity unavailable")
        if frame.map_id != grid["map_id"]:
            raise ValueError("RGB-D frame and live grid belong to different maps")
        frame = self._validated_frame(frame)
        pose = base_xy_yaw_from_transform(frame.T_map_base)
        revision, views = 0, []
        token = self.anchor_plan_change_token()
        if self.snapshot_path.is_file():
            with closing(self._connect_ro()) as conn:
                conn.execute("BEGIN")
                revision, views = read_plan(conn, grid)
        target = match_pose(views, pose, radius_m=radius_m, yaw_tol_deg=yaw_tol_deg,
                            new_station=new_station, station=station)
        changed = target.action != "refresh"
        plan_rev = revision + int(changed)
        result = {
            "status": "dry_run" if dry_run else "ok", "action": target.action,
            "station_index": target.station_index, "yaw_index": target.yaw_index,
            "position": list(target.position), "yaw_deg": round(math.degrees(target.yaw_rad), 2),
            "measured_pose": {"x": pose[0], "y": pose[1], "yaw_deg": round(math.degrees(pose[2]), 2)},
            "nearest_station_index": target.closest_station, "nearest_distance_m": target.distance_m,
            "nearest_yaw_error_deg": target.yaw_error_deg,
            "map_id": frame.map_id, "plan_revision": plan_rev, "timestamp_ns": int(frame.timestamp_ns),
        }
        if dry_run:
            return result

        if not self.snapshot_path.is_file():
            self.ensure_initialized()

        def extend(conn):
            # Do not insert a view selected against a plan that changed during PNG encoding.
            if self.anchor_plan_change_token() != token or read_plan(conn, grid)[0] != revision:
                raise RuntimeError("Anchor plan changed during capture. Run snap again.")
            append_view(conn, target, grid, plan_rev)

        slot = self._save_snapshot(
            target.station_index, target.yaw_index, "manual-" + uuid.uuid4().hex, frame, plan_rev,
            simulated=False, before_insert=extend if changed else None, accept_identical=True,
        )
        if slot not in ("first", "last"):
            raise RuntimeError(f"Snapshot not saved ({slot}). Run snap again.")
        if changed:
            self._signal_anchor_plan_change()
        return {**result, "slot": slot}

    def record_snapshot(
        self,
        station_index: int,
        yaw_index: int,
        visit_id: str,
        frame: RGBDFrame,
        *,
        xy_tol_m: float = 0.10,
        yaw_tol_deg: float = 10.0,
        simulated: bool = False,
    ) -> str:
        """Validate pose tolerance, write immutable snapshot files, and atomically update SQLite."""
        if not isinstance(visit_id, str) or not visit_id.strip():
            raise ValueError("visit_id must be a nonempty string")
        frame = self._validated_frame(frame)
        bx, by, byaw = base_xy_yaw_from_transform(frame.T_map_base)

        with closing(self._connect_ro()) as ro:
            plan_map = ro.execute("SELECT map_id FROM snapshot_meta WHERE id=1").fetchone()
            if frame.map_id and plan_map is not None and plan_map["map_id"] and frame.map_id != plan_map["map_id"]:
                raise ValueError("L2 frame belongs to a different map than the active snapshot plan")
            view = ro.execute(
                "SELECT * FROM anchor_views WHERE station_index = ? AND yaw_index = ?",
                (int(station_index), int(yaw_index)),
            ).fetchone()
            if view is None:
                raise ValueError(f"Anchor view ({station_index}, {yaw_index}) does not exist in active plan")
            dist = math.hypot(bx - float(view["pos_x"]), by - float(view["pos_y"]))
            dyaw = abs(math.remainder(byaw - float(view["yaw_rad"]), 2.0 * math.pi))
            if dist > xy_tol_m or dyaw > math.radians(yaw_tol_deg):
                raise ValueError(
                    f"Measured base pose outside tolerance: dist={dist:.3f}m (max {xy_tol_m}m), "
                    f"dyaw={math.degrees(dyaw):.1f}deg (max {yaw_tol_deg}deg)"
                )
            if (
                view["status"] == "fresh"
                and visit_id in {view["first_visit_id"], view["last_visit_id"]}
            ):
                return "same_visit"
            plan_rev = int(view["plan_revision"])

        return self._save_snapshot(station_index, yaw_index, visit_id, frame, plan_rev, simulated=simulated)

    def _save_snapshot(
        self, station_index: int, yaw_index: int, visit_id: str, frame: RGBDFrame,
        plan_rev: int, *, simulated: bool, accept_identical: bool = False,
        before_insert: Callable[[sqlite3.Connection], None] | None = None,
    ) -> str:
        # Encode files into an immutable generation directory BEFORE taking the write lock
        gen_name = f"gen_{int(frame.timestamp_ns)}_{uuid.uuid4().hex[:8]}"
        rel_dir = Path(f"plan_r{plan_rev:04d}") / f"station_{int(station_index):04d}" / f"yaw_{int(yaw_index):03d}" / gen_name
        abs_dir = self.snapshots_dir / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = abs_dir / "rgb.png"
        depth_path = abs_dir / "depth_m.npy"
        try:
            ok, png_buf = cv2.imencode(".png", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise OSError("Failed to encode RGB PNG")
            png_bytes = png_buf.tobytes()
            rgb_path.write_bytes(png_bytes)
            np.save(depth_path, frame.depth_m, allow_pickle=False)
            rgb_sha = hashlib.sha256(png_bytes).hexdigest()
        except Exception:
            shutil.rmtree(abs_dir, ignore_errors=True)
            raise

        intr_json = json.dumps(frame.intrinsics.to_dict())
        t_cam_json = json.dumps(frame.T_map_camera.tolist())
        t_base_json = json.dumps(frame.T_map_base.tolist())
        now = time.time_ns()
        obsolete_dir: Path | None = None

        try:
            with closing(self._connect_rw()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if before_insert is not None:
                        before_insert(conn)
                    cur_view = conn.execute(
                        "SELECT * FROM anchor_views WHERE station_index = ? AND yaw_index = ?",
                        (int(station_index), int(yaw_index)),
                    ).fetchone()
                    if cur_view is None or int(cur_view["plan_revision"]) != plan_rev:
                        conn.execute("ROLLBACK")
                        shutil.rmtree(abs_dir, ignore_errors=True)
                        return "superseded_plan"

                    first_row = conn.execute(
                        "SELECT * FROM snapshots WHERE station_index = ? AND yaw_index = ? AND slot = 'first'",
                        (int(station_index), int(yaw_index)),
                    ).fetchone()
                    last_row = conn.execute(
                        "SELECT * FROM snapshots WHERE station_index = ? AND yaw_index = ? AND slot = 'last'",
                        (int(station_index), int(yaw_index)),
                    ).fetchone()
                    latest_row = last_row if last_row is not None else first_row

                    if latest_row is not None:
                        if int(frame.timestamp_ns) <= int(latest_row["timestamp_ns"]):
                            conn.execute("ROLLBACK")
                            shutil.rmtree(abs_dir, ignore_errors=True)
                            # The L3 subscriber can win the race for this exact exposure.
                            if (accept_identical and cur_view["status"] == "fresh"
                                    and latest_row["timestamp_ns"] == frame.timestamp_ns
                                    and latest_row["frame_id"] == frame.frame_id
                                    and latest_row["rgb_sha256"] == rgb_sha):
                                return str(latest_row["slot"])
                            return "stale_frame"
                        if (
                            cur_view["status"] == "fresh"
                            and visit_id in {cur_view["first_visit_id"], cur_view["last_visit_id"]}
                        ):
                            conn.execute("ROLLBACK")
                            shutil.rmtree(abs_dir, ignore_errors=True)
                            return "same_visit"

                    slot = "first" if first_row is None else "last"
                    if slot == "last" and last_row is not None:
                        obsolete_dir = (self.snapshots_dir / str(last_row["rgb_relpath"])).parent

                    conn.execute(
                        """INSERT OR REPLACE INTO snapshots
                           (station_index, yaw_index, slot, plan_revision, visit_id, frame_id, timestamp_ns,
                            clock_domain, simulated, rgb_relpath, depth_relpath, intrinsics_json,
                            T_map_camera_json, T_map_base_json, rgb_sha256)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            int(station_index),
                            int(yaw_index),
                            slot,
                            plan_rev,
                            visit_id,
                            int(frame.frame_id),
                            int(frame.timestamp_ns),
                            str(frame.clock_domain),
                            int(bool(simulated)),
                            str(rel_dir / "rgb.png"),
                            str(rel_dir / "depth_m.npy"),
                            intr_json,
                            t_cam_json,
                            t_base_json,
                            rgb_sha,
                        ),
                    )
                    first_vid = visit_id if slot == "first" else cur_view["first_visit_id"]
                    last_vid = visit_id
                    conn.execute(
                        """UPDATE anchor_views
                           SET status = 'fresh',
                               stale_reason = NULL,
                               first_visit_id = ?,
                               last_visit_id = ?,
                               last_captured_ns = ?,
                               updated_at_ns = ?
                           WHERE station_index = ? AND yaw_index = ?""",
                        (first_vid, last_vid, int(frame.timestamp_ns), now, int(station_index), int(yaw_index)),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except Exception:
            shutil.rmtree(abs_dir, ignore_errors=True)
            raise

        if obsolete_dir is not None and obsolete_dir != abs_dir:
            shutil.rmtree(obsolete_dir, ignore_errors=True)
        return slot

    def mark_views_stale(self, items: Sequence[tuple[int, int, str]]) -> int:
        """Mark currently 'fresh' anchor views as 'stale' with a reason."""
        if not items:
            return 0
        now = time.time_ns()
        changed = 0
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for si, yi, reason in items:
                    cur = conn.execute(
                        """UPDATE anchor_views
                           SET status = 'stale', stale_reason = ?, updated_at_ns = ?
                           WHERE station_index = ? AND yaw_index = ? AND status = 'fresh'""",
                        (str(reason), now, int(si), int(yi)),
                    )
                    changed += cur.rowcount
                conn.execute("COMMIT")
                return changed
            except Exception:
                conn.execute("ROLLBACK")
                raise

    @contextmanager
    def pin_snapshots_for_search(
        self,
        *,
        only_views: Sequence[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]]:
        """Pin a coherent read-only view of snapshots using hardlinks without holding DB locks during VLM inference."""
        filter_set = {(int(s), int(y)) for s, y in only_views} if only_views is not None else None
        with closing(self._connect_ro()) as conn:
            conn.execute("BEGIN")
            try:
                wmeta = conn.execute("SELECT * FROM snapshot_meta WHERE id = 1").fetchone()
                pmeta = conn.execute("SELECT * FROM anchor_plan_meta WHERE id = 1").fetchone()
                views_rows = conn.execute(
                    "SELECT * FROM anchor_views ORDER BY station_index, yaw_index"
                ).fetchall()
                snaps_rows = conn.execute(
                    "SELECT * FROM snapshots ORDER BY station_index, yaw_index, slot"
                ).fetchall()
            finally:
                conn.execute("COMMIT")

        plan_info = {
            "map_id": (pmeta["map_id"] if pmeta else None) or (wmeta["map_id"] if wmeta else "slam_map"),
            "plan_revision": int(pmeta["plan_revision"]) if pmeta else 0,
            "plan_sha256": pmeta["plan_sha256"] if pmeta else "",
        }
        views = [
            {
                "station_index": int(v["station_index"]),
                "yaw_index": int(v["yaw_index"]),
                "position": [float(v["pos_x"]), float(v["pos_y"])],
                "yaw_rad": float(v["yaw_rad"]),
                "expected_object_ids": json.loads(v["expected_object_ids_json"]),
                "status": str(v["status"]),
                "stale_reason": v["stale_reason"],
            }
            for v in views_rows
        ]
        view_by_key = {(v["station_index"], v["yaw_index"]): v for v in views}
        slots_by_key: dict[tuple[int, int], dict[str, sqlite3.Row]] = {}
        for s in snaps_rows:
            key = (int(s["station_index"]), int(s["yaw_index"]))
            if filter_set is not None and key not in filter_set:
                continue
            slots_by_key.setdefault(key, {})[str(s["slot"])] = s

        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".search-", dir=self.snapshots_dir) as work:
            work_path = Path(work)
            latest_group: list[dict[str, Any]] = []
            history_group: list[dict[str, Any]] = []

            for key, slot_map in sorted(slots_by_key.items()):
                view = view_by_key.get(key)
                if view is None:
                    continue
                has_last = "last" in slot_map
                for slot in ("last", "first") if has_last else ("first",):
                    if slot not in slot_map:
                        continue
                    s = slot_map[slot]
                    src_rgb = self.snapshots_dir / str(s["rgb_relpath"])
                    src_depth = self.snapshots_dir / str(s["depth_relpath"])
                    if not src_rgb.is_file() or not src_depth.is_file():
                        continue
                    pinned_dir = work_path / f"s_{key[0]:04d}_y_{key[1]:03d}_{slot}"
                    pinned_dir.mkdir(parents=True, exist_ok=True)
                    _link_or_copy(src_rgb, pinned_dir / "rgb.png")
                    _link_or_copy(src_depth, pinned_dir / "depth_m.npy")
                    item = {
                        "view": view,
                        "slot": slot,
                        "pinned_dir": pinned_dir,
                        "meta": {
                            "visit_id": s["visit_id"],
                            "frame_id": int(s["frame_id"]),
                            "timestamp_ns": int(s["timestamp_ns"]),
                            "clock_domain": s["clock_domain"],
                            "simulated": bool(s["simulated"]),
                            "intrinsics": json.loads(s["intrinsics_json"]),
                            "T_map_camera": json.loads(s["T_map_camera_json"]),
                            "T_map_base": json.loads(s["T_map_base_json"]),
                            "rgb_sha256": s["rgb_sha256"],
                        },
                    }
                    if slot == "first" and has_last:
                        history_group.append(item)
                    else:
                        latest_group.append(item)

            yield plan_info, views, latest_group, history_group

    def list_anchor_views(self, status_filter: str | None = None) -> list[dict[str, Any]]:
        if status_filter is not None and status_filter not in VALID_VIEW_STATUSES:
            raise ValueError(f"status_filter must be one of {sorted(VALID_VIEW_STATUSES)} or None")
        if not self.snapshot_path.is_file():
            return []
        with closing(self._connect_ro()) as conn:
            if status_filter is None:
                rows = conn.execute(
                    "SELECT * FROM anchor_views ORDER BY station_index, yaw_index"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM anchor_views WHERE status = ? ORDER BY station_index, yaw_index",
                    (status_filter,),
                ).fetchall()
        return [
            {
                "station_index": int(r["station_index"]),
                "yaw_index": int(r["yaw_index"]),
                "plan_revision": int(r["plan_revision"]),
                "region_id": int(r["region_id"]),
                "position": [float(r["pos_x"]), float(r["pos_y"])],
                "yaw_rad": float(r["yaw_rad"]),
                "yaw_deg": round(math.degrees(float(r["yaw_rad"])), 2),
                "expected_object_ids": json.loads(r["expected_object_ids_json"]),
                "status": str(r["status"]),
                "stale_reason": r["stale_reason"],
                "last_captured_ns": r["last_captured_ns"],
            }
            for r in rows
        ]

    def list_snapshot_images(self) -> list[dict[str, Any]]:
        """Return image metadata for the current plan; image bytes stay on disk."""
        if not self.snapshot_path.is_file():
            return []
        with closing(self._connect_ro()) as conn:
            rows = conn.execute(
                """SELECT s.station_index, s.yaw_index, s.slot, s.timestamp_ns,
                          s.rgb_relpath, s.plan_revision
                   FROM snapshots AS s
                   JOIN anchor_views AS v ON v.station_index=s.station_index
                       AND v.yaw_index=s.yaw_index AND v.plan_revision=s.plan_revision
                   ORDER BY s.station_index, s.yaw_index, s.slot"""
            ).fetchall()
        return [dict(row) for row in rows]

    def snapshot_rgb_path(self, station_index: int, yaw_index: int, slot: str) -> Path | None:
        """Resolve a current-plan RGB image without accepting a path from the caller."""
        if slot not in ("first", "last") or not self.snapshot_path.is_file():
            return None
        with closing(self._connect_ro()) as conn:
            row = conn.execute(
                """SELECT s.rgb_relpath FROM snapshots AS s
                   JOIN anchor_views AS v ON v.station_index=s.station_index
                       AND v.yaw_index=s.yaw_index AND v.plan_revision=s.plan_revision
                   WHERE s.station_index=? AND s.yaw_index=? AND s.slot=?""",
                (int(station_index), int(yaw_index), slot),
            ).fetchone()
        if row is None:
            return None
        root = self.snapshots_dir.resolve()
        candidate = (root / row["rgb_relpath"]).resolve()
        return candidate if candidate.is_relative_to(root) and candidate.is_file() else None

    def validate_active_plan(self, *, live_map_id: str | None = None,
                             live_grid_sha256: str | None = None) -> None:
        """Guard physical navigation against a plan from another SLAM map."""
        with closing(self._connect_ro()) as snapshots:
            plan = snapshots.execute("SELECT map_id FROM anchor_plan_meta WHERE id=1").fetchone()
            control = snapshots.execute("SELECT grid_sha256 FROM snapshot_control WHERE id=1").fetchone()
        if plan is None:
            raise ValueError("No anchor plan")
        if live_map_id is not None and live_map_id != plan["map_id"]:
            raise ValueError("Anchor plan belongs to a different SLAM map")
        if live_grid_sha256 is not None and control["grid_sha256"] != live_grid_sha256:
            raise ValueError("Occupancy grid changed since anchor planning")

    def get_world_summary(self) -> dict[str, Any]:
        object_map = self.objects.read_boxes()

        pmeta = None
        view_counts = {}
        if self.snapshot_path.is_file():
            with closing(self._connect_ro()) as conn:
                pmeta = conn.execute(
                    "SELECT plan_revision, map_id, anchor_count, photo_count FROM anchor_plan_meta WHERE id=1"
                ).fetchone()
                view_counts = dict(conn.execute(
                    "SELECT status, COUNT(*) FROM anchor_views GROUP BY status").fetchall())

        fresh = int(view_counts.get("fresh", 0))
        stale = int(view_counts.get("stale", 0))
        unvisited = int(view_counts.get("unvisited", 0))
        return {
            "initialized": self.objects.path.is_file() or self.snapshot_path.is_file(),
            "db_path": str(self.objects.path),
            "snapshot_db_path": str(self.snapshot_path),
            "map_id": pmeta["map_id"] if pmeta else object_map["map_id"],
            "grid_revision": 0,
            "object_revision": object_map["revision"],
            "plan_revision": int(pmeta["plan_revision"]) if pmeta else 0,
            "has_grid": False,
            "grid": None,
            "object_count": len(object_map["boxes"]),
            "anchor_plan": (
                {"plan_revision": int(pmeta["plan_revision"]),
                 "anchor_count": int(pmeta["anchor_count"]),
                 "photo_count": int(pmeta["photo_count"])} if pmeta else None
            ),
            "anchor_views": {"total": fresh + stale + unvisited,
                             "fresh": fresh, "stale": stale, "unvisited": unvisited},
        }

    def mark_all_stale(self, reason: str) -> int:
        self.ensure_initialized()
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                count = conn.execute("UPDATE anchor_views SET status='stale', stale_reason=? WHERE status='fresh'",
                                     (reason,)).rowcount
                conn.execute("COMMIT")
                return int(count)
            except Exception:
                conn.execute("ROLLBACK")
                raise
