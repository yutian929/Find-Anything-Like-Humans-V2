"""SQLite stores for the object map and anchor snapshot map, with legacy unified mode."""
from __future__ import annotations

from collections import deque
from contextlib import closing, contextmanager
from dataclasses import asdict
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
from typing import Any, Iterator, Sequence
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


SCHEMA_VERSION = 2
VALID_INSTANCE_STATES = frozenset({"present", "uncertain", "absent"})
VALID_VIEW_STATUSES = frozenset({"unvisited", "fresh", "stale"})

_DDL = """
CREATE TABLE IF NOT EXISTS world_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    session_id TEXT NOT NULL,
    map_id TEXT,
    coordinate_frame TEXT NOT NULL CHECK (coordinate_frame = 'map'),
    grid_revision INTEGER NOT NULL DEFAULT 0,
    instance_revision INTEGER NOT NULL DEFAULT 0,
    plan_revision INTEGER NOT NULL DEFAULT 0,
    camera_json TEXT,
    updated_at_ns INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshot_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    session_id TEXT NOT NULL,
    map_id TEXT,
    coordinate_frame TEXT NOT NULL CHECK (coordinate_frame = 'map'),
    revision INTEGER NOT NULL CHECK (revision >= 0),
    frame_id INTEGER,
    timestamp_ns INTEGER,
    committed_at_ns INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS grid_map (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    map_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    resolution REAL NOT NULL CHECK (resolution > 0),
    origin_x REAL NOT NULL,
    origin_y REAL NOT NULL,
    rows_text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    timestamp_ns INTEGER NOT NULL,
    committed_at_ns INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS global_instances (
    global_id INTEGER PRIMARY KEY,
    state TEXT NOT NULL DEFAULT 'present' CHECK (state IN ('present', 'uncertain', 'absent')),
    min_x REAL NOT NULL,
    min_y REAL NOT NULL,
    min_z REAL NOT NULL,
    max_x REAL NOT NULL,
    max_y REAL NOT NULL,
    max_z REAL NOT NULL,
    obb_corners_json TEXT,
    geometry_version INTEGER NOT NULL DEFAULT 1,
    frame_id INTEGER,
    timestamp_ns INTEGER,
    CHECK (min_x < max_x AND min_y < max_y AND min_z < max_z)
);

CREATE TABLE IF NOT EXISTS anchor_plan_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    plan_revision INTEGER NOT NULL CHECK (plan_revision > 0),
    map_id TEXT,
    plan_sha256 TEXT NOT NULL,
    grid_revision_used INTEGER NOT NULL,
    instance_revision_used INTEGER NOT NULL,
    anchor_count INTEGER NOT NULL,
    photo_count INTEGER NOT NULL,
    covered_object_ids_json TEXT NOT NULL,
    uncovered_object_ids_json TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    created_at_ns INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS anchor_views (
    station_index INTEGER NOT NULL,
    yaw_index INTEGER NOT NULL,
    plan_revision INTEGER NOT NULL,
    region_id INTEGER NOT NULL DEFAULT 0,
    pos_x REAL NOT NULL,
    pos_y REAL NOT NULL,
    yaw_rad REAL NOT NULL,
    expected_object_ids_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('unvisited', 'fresh', 'stale')),
    stale_reason TEXT,
    first_visit_id TEXT,
    last_visit_id TEXT,
    last_captured_ns INTEGER,
    updated_at_ns INTEGER NOT NULL,
    PRIMARY KEY (station_index, yaw_index)
);

CREATE TABLE IF NOT EXISTS snapshots (
    station_index INTEGER NOT NULL,
    yaw_index INTEGER NOT NULL,
    slot TEXT NOT NULL CHECK (slot IN ('first', 'last')),
    plan_revision INTEGER NOT NULL,
    visit_id TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    timestamp_ns INTEGER NOT NULL,
    clock_domain TEXT NOT NULL,
    simulated INTEGER NOT NULL,
    rgb_relpath TEXT NOT NULL,
    depth_relpath TEXT NOT NULL,
    intrinsics_json TEXT NOT NULL,
    T_map_camera_json TEXT NOT NULL,
    T_map_base_json TEXT NOT NULL,
    rgb_sha256 TEXT NOT NULL,
    PRIMARY KEY (station_index, yaw_index, slot)
);
"""


def _instance_to_row(instance: dict[str, Any], frame_id: int, timestamp_ns: int) -> tuple:
    gid = int(instance["id"])
    state = str(instance.get("state", "present"))
    if state not in VALID_INSTANCE_STATES:
        raise ValueError(f"Invalid instance state {state!r} for global_id={gid}")
    corners = instance["corners"]
    if len(corners) != 8 or any(len(c) != 3 for c in corners):
        raise ValueError(f"Global instance {gid} must have 8 3D corners")
    axes = tuple(zip(*corners))
    if not all(math.isfinite(float(v)) for axis in axes for v in axis):
        raise ValueError(f"Global instance {gid} has non-finite corners")
    lower = tuple(float(min(axis)) for axis in axes)
    upper = tuple(float(max(axis)) for axis in axes)
    if any(lo >= hi for lo, hi in zip(lower, upper)):
        raise ValueError(f"Global instance {gid} has a degenerate AABB")
    geom_ver = int(instance.get("geometry_version", 1))
    corners_json = json.dumps([[float(x) for x in c] for c in corners])
    return (gid, state, *lower, *upper, corners_json, geom_ver, int(frame_id), int(timestamp_ns))


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _calibration_compatible(old: dict[str, Any] | None, new: dict[str, Any] | None) -> bool:
    """Ignore small live-TF jitter, while rejecting a changed camera or mount."""
    if not old or not new:
        return old == new
    try:
        a, b = old["camera"], new["camera"]
        if (int(a["width"]), int(a["height"])) != (int(b["width"]), int(b["height"])):
            return False
        if any(abs(float(a[k]) - float(b[k])) > 0.5 for k in ("fx", "fy", "cx", "cy")):
            return False
        am, bm = old["mount"], new["mount"]
        if any(abs(float(x) - float(y)) > 0.01 for x, y in zip(
                am["position_in_base_m"], bm["position_in_base_m"])):
            return False
        if any(abs(float(am[k]) - float(bm[k])) > 0.5 for k in
               ("roll_deg", "pitch_deg", "yaw_deg")):
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _planning_scene_compatible(source: dict[str, Any], current: dict[str, Any],
                               *, bounds_tol_m: float = 0.10) -> bool:
    """Allow frame-to-frame box jitter while rejecting a changed planning scene."""
    if source.get("name") != current.get("name") or source.get("grid") != current.get("grid"):
        return False
    return _object_bounds_compatible(source.get("objects", ()), current.get("objects", ()),
                                     bounds_tol_m=bounds_tol_m)


def _object_bounds_compatible(source: Sequence[dict[str, Any]], current: Sequence[dict[str, Any]],
                              *, bounds_tol_m: float = 0.10) -> bool:
    old = {o["id"]: o for o in source}
    new = {o["id"]: o for o in current}
    if old.keys() != new.keys():
        return False
    try:
        return all(abs(float(a) - float(b)) <= bounds_tol_m
                   for oid in old for edge in ("min", "max")
                   for a, b in zip(old[oid]["aabb"][edge], new[oid]["aabb"][edge]))
    except (KeyError, TypeError, ValueError):
        return False


class WorldDatabase:
    """WAL coordinator for split map stores; unified mode remains for old data readers."""

    def __init__(self, db_path: str | Path, snapshots_dir: str | Path | None = None,
                 snapshot_db_path: str | Path | None = None,
                 object_refs_dir: str | Path | None = None):
        self.path = Path(db_path).expanduser().resolve()
        self.snapshot_path = Path(snapshot_db_path).expanduser().resolve() if snapshot_db_path is not None else self.path
        self.split = self.snapshot_path != self.path
        self.object_refs_dir = (Path(object_refs_dir).expanduser().resolve()
                                if object_refs_dir is not None else self.path.parent / "object_refs")
        self.snapshots_dir = (
            Path(snapshots_dir).expanduser().resolve()
            if snapshots_dir is not None
            else self.path.parent / "snapshots"
        )

    def _connect_rw(self, timeout: float = 10.0, *, snapshot: bool = False) -> sqlite3.Connection:
        path = self.snapshot_path if snapshot else self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower()
        if mode != "wal":
            conn.close()
            raise RuntimeError(f"Could not enable WAL mode on {path} (got {mode})")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        return conn

    def _connect_ro(self, timeout: float = 5.0, *, snapshot: bool = False) -> sqlite3.Connection:
        path = self.snapshot_path if snapshot else self.path
        if not path.is_file():
            raise FileNotFoundError(f"World database does not exist yet: {path}")
        conn = sqlite3.connect(
            path.as_uri() + "?mode=ro",
            uri=True,
            timeout=timeout,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        return conn

    def ensure_initialized(self, session_id: str | None = None, map_id: str | None = None) -> None:
        now = time.time_ns()
        sid = session_id or uuid.uuid4().hex

        if self.split:
            object_tables = {"world_meta", "grid_map", "global_instances"}
            with closing(self._connect_rw()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for stmt in _DDL.split(";"):
                        s = stmt.strip()
                        if any(s.startswith(f"CREATE TABLE IF NOT EXISTS {name} ") for name in object_tables):
                            conn.execute(s)
                    conn.execute("""CREATE TABLE IF NOT EXISTS object_events
                        (event_id INTEGER PRIMARY KEY AUTOINCREMENT, instance_revision INTEGER NOT NULL,
                         change_kind TEXT NOT NULL, object_ids_json TEXT NOT NULL, created_at_ns INTEGER NOT NULL)""")
                    conn.execute("""CREATE TABLE IF NOT EXISTS tracking_checkpoint
                        (id INTEGER PRIMARY KEY CHECK (id=1), instance_revision INTEGER NOT NULL,
                         map_id TEXT, grid_sha256 TEXT, camera_sha256 TEXT,
                         camera_json TEXT, payload BLOB NOT NULL, payload_path TEXT,
                         payload_sha256 TEXT, created_at_ns INTEGER NOT NULL)""")
                    if "camera_json" not in {r[1] for r in conn.execute("PRAGMA table_info(tracking_checkpoint)")}:
                        conn.execute("ALTER TABLE tracking_checkpoint ADD COLUMN camera_json TEXT")
                    if "payload_path" not in {r[1] for r in conn.execute("PRAGMA table_info(tracking_checkpoint)")}:
                        conn.execute("ALTER TABLE tracking_checkpoint ADD COLUMN payload_path TEXT")
                    if "payload_sha256" not in {r[1] for r in conn.execute("PRAGMA table_info(tracking_checkpoint)")}:
                        conn.execute("ALTER TABLE tracking_checkpoint ADD COLUMN payload_sha256 TEXT")
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    conn.execute("""INSERT OR IGNORE INTO world_meta
                        (id, session_id, map_id, coordinate_frame, updated_at_ns)
                        VALUES (1, ?, ?, 'map', ?)""", (sid, map_id, now))
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            with closing(self._connect_rw(snapshot=True)) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for stmt in _DDL.split(";"):
                        s = stmt.strip()
                        if s.startswith("CREATE TABLE IF NOT EXISTS ") and not any(
                            s.startswith(f"CREATE TABLE IF NOT EXISTS {name} ") for name in object_tables):
                            conn.execute(s)
                    conn.execute("""CREATE TABLE IF NOT EXISTS snapshot_control
                        (id INTEGER PRIMARY KEY CHECK (id=1), applied_event_id INTEGER NOT NULL DEFAULT 0,
                         calibration_sha256 TEXT, calibration_json TEXT, grid_sha256 TEXT)""")
                    if "calibration_json" not in {r[1] for r in conn.execute("PRAGMA table_info(snapshot_control)")}:
                        conn.execute("ALTER TABLE snapshot_control ADD COLUMN calibration_json TEXT")
                    conn.execute("INSERT OR IGNORE INTO snapshot_control (id) VALUES (1)")
                    conn.execute("""INSERT OR IGNORE INTO snapshot_meta
                        (id, session_id, map_id, coordinate_frame, revision, committed_at_ns)
                        VALUES (1, ?, ?, 'map', 0, ?)""", (sid, map_id, now))
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            return
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _DDL.split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s)
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                row = conn.execute("SELECT id FROM world_meta WHERE id = 1").fetchone()
                if row is None:
                    conn.execute(
                        """INSERT INTO world_meta
                           (id, session_id, map_id, coordinate_frame, grid_revision, instance_revision, plan_revision, updated_at_ns)
                           VALUES (1, ?, ?, 'map', 0, 0, 0, ?)""",
                        (sid, map_id, now),
                    )
                srow = conn.execute("SELECT id FROM snapshot_meta WHERE id = 1").fetchone()
                if srow is None:
                    conn.execute(
                        """INSERT INTO snapshot_meta
                           (id, session_id, map_id, coordinate_frame, revision, committed_at_ns)
                           VALUES (1, ?, ?, 'map', 0, ?)""",
                        (sid, map_id, now),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def start_fast_session(
        self,
        session_id: str | None = None,
        map_id: str | None = None,
        reset_instances: bool = True,
    ) -> str:
        sid = session_id or uuid.uuid4().hex
        now = time.time_ns()
        self.ensure_initialized(session_id=sid, map_id=map_id)
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if reset_instances:
                    conn.execute("DELETE FROM global_instances")
                    if self.split:
                        conn.execute("DELETE FROM tracking_checkpoint")
                    conn.execute(
                        """UPDATE world_meta
                           SET session_id = ?, map_id = COALESCE(?, map_id),
                               instance_revision = 0, updated_at_ns = ?
                           WHERE id = 1""",
                        (sid, map_id, now),
                    )
                    if not self.split:
                        conn.execute(
                            """UPDATE snapshot_meta
                               SET session_id = ?, map_id = COALESCE(?, map_id),
                                   revision = 0, frame_id = NULL, timestamp_ns = NULL, committed_at_ns = ?
                               WHERE id = 1""",
                            (sid, map_id, now),
                        )
                else:
                    conn.execute(
                        "UPDATE world_meta SET session_id = ?, updated_at_ns = ? WHERE id = 1",
                        (sid, now),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        if self.split and reset_instances:
            with closing(self._connect_rw(snapshot=True)) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute("UPDATE anchor_views SET status='stale', stale_reason='object_map_reset' WHERE status='fresh'")
                    conn.execute("UPDATE snapshot_meta SET session_id=?, map_id=COALESCE(?,map_id), committed_at_ns=? WHERE id=1", (sid, map_id, now))
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        return sid

    def upsert_grid(self, grid: GridData) -> int:
        """Insert or update 2D occupancy grid. Skips rewrite if content_sha256 is unchanged."""
        self.ensure_initialized(map_id=grid.map_id)
        now = time.time_ns()
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT revision, content_sha256 FROM grid_map WHERE id = 1"
                ).fetchone()
                if existing is not None and existing["content_sha256"] == grid.content_sha256:
                    conn.execute("COMMIT")
                    return int(existing["revision"])
                next_rev = 1 if existing is None else int(existing["revision"]) + 1
                rows_text = "\n".join(grid.rows)
                conn.execute("DELETE FROM grid_map")
                conn.execute(
                    """INSERT INTO grid_map
                       (id, map_id, revision, width, height, resolution, origin_x, origin_y,
                        rows_text, content_sha256, timestamp_ns, committed_at_ns)
                       VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        grid.map_id,
                        next_rev,
                        grid.width,
                        grid.height,
                        grid.resolution,
                        grid.origin[0],
                        grid.origin[1],
                        rows_text,
                        grid.content_sha256,
                        grid.timestamp_ns,
                        now,
                    ),
                )
                conn.execute(
                    """UPDATE world_meta
                       SET map_id = COALESCE(?, map_id), grid_revision = ?, updated_at_ns = ?
                       WHERE id = 1""",
                    (grid.map_id, next_rev, now),
                )
                conn.execute("COMMIT")
                return next_rev
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def update_camera_calibration(self, camera_config: dict[str, Any]) -> None:
        self.ensure_initialized()
        now = time.time_ns()
        payload = json.dumps(camera_config, ensure_ascii=False)
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE world_meta SET camera_json = ?, updated_at_ns = ? WHERE id = 1",
                    (payload, now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def publish_instances(
        self,
        tracking_snapshot: dict[str, Any],
        *,
        states: Sequence[str] = ("present",),
        map_id: str | None = None,
        camera_config: dict[str, Any] | None = None,
        checkpoint_blob: bytes | None = None,
    ) -> int:
        allowed = frozenset(states)
        if not allowed or not allowed <= VALID_INSTANCE_STATES:
            raise ValueError(f"Invalid states filter: {states!r}")
        frame_id = int(tracking_snapshot["frame_id"])
        timestamp_ns = int(tracking_snapshot["timestamp_ns"])
        rows = [
            _instance_to_row(inst, frame_id, timestamp_ns)
            for inst in tracking_snapshot.get("globals", ())
            if inst.get("state", "present") in allowed
        ]
        self.ensure_initialized(map_id=map_id)
        now = time.time_ns()
        cam_json = json.dumps(camera_config, ensure_ascii=False) if camera_config is not None else None
        staged_ref = self._stage_object_references(checkpoint_blob) if self.split and checkpoint_blob is not None else None
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                previous = {int(r["global_id"]): (str(r["state"]), tuple(float(r[k]) for k in
                    ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z"))) for r in conn.execute(
                    "SELECT global_id, state, min_x, min_y, min_z, max_x, max_y, max_z FROM global_instances")} if self.split else {}
                conn.execute("DELETE FROM global_instances")
                if rows:
                    conn.executemany(
                        """INSERT INTO global_instances
                           (global_id, state, min_x, min_y, min_z, max_x, max_y, max_z,
                            obb_corners_json, geometry_version, frame_id, timestamp_ns)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        rows,
                    )
                conn.execute(
                    """UPDATE world_meta
                       SET map_id = COALESCE(?, map_id),
                           instance_revision = instance_revision + 1,
                           camera_json = COALESCE(?, camera_json),
                           updated_at_ns = ?
                       WHERE id = 1""",
                    (map_id, cam_json, now),
                )
                if not self.split:
                    conn.execute(
                        """UPDATE snapshot_meta
                           SET map_id = COALESCE(?, map_id),
                               revision = revision + 1,
                               frame_id = ?,
                               timestamp_ns = ?,
                               committed_at_ns = ?
                           WHERE id = 1""",
                        (map_id, frame_id, timestamp_ns, now),
                    )
                rev = conn.execute("SELECT instance_revision FROM world_meta WHERE id = 1").fetchone()[0]
                if self.split:
                    current = {int(r[0]): (str(r[1]), tuple(float(v) for v in r[2:8])) for r in rows}
                    changed = sorted(k for k in previous.keys() | current.keys()
                        if k not in previous or k not in current or previous[k][0] != current[k][0]
                        or any(abs(a - b) > 0.10 for a, b in zip(previous[k][1], current[k][1])))
                    if changed:
                        conn.execute("""INSERT INTO object_events
                            (instance_revision, change_kind, object_ids_json, created_at_ns)
                            VALUES (?, 'object_map', ?, ?)""", (rev, json.dumps(changed), now))
                    if checkpoint_blob is not None:
                        grid_row = conn.execute("SELECT content_sha256 FROM grid_map WHERE id=1").fetchone()
                        meta_row = conn.execute("SELECT map_id, camera_json FROM world_meta WHERE id=1").fetchone()
                        camera_sha = hashlib.sha256(meta_row["camera_json"].encode()).hexdigest() if meta_row["camera_json"] else None
                        conn.execute("""INSERT OR REPLACE INTO tracking_checkpoint
                            (id, instance_revision, map_id, grid_sha256, camera_sha256, camera_json,
                             payload, payload_path, payload_sha256, created_at_ns)
                            VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (rev, meta_row["map_id"],
                            grid_row[0] if grid_row else None, camera_sha, meta_row["camera_json"],
                            b"", staged_ref[0], staged_ref[1], now))
                conn.execute("COMMIT")
                return int(rev)
            except Exception:
                conn.execute("ROLLBACK")
                if staged_ref:
                    (self.object_refs_dir / staged_ref[0]).unlink(missing_ok=True)
                raise

    def _stage_object_references(self, payload: bytes) -> tuple[str, str]:
        """Write an immutable generation before atomically publishing its DB pointer."""
        self.object_refs_dir.mkdir(parents=True, exist_ok=True)
        name = f"gen_{uuid.uuid4().hex}.bin"
        target = self.object_refs_dir / name
        fd, temp_name = tempfile.mkstemp(prefix=".ref_", dir=self.object_refs_dir)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, target)
            if os.name == "posix":
                directory_fd = os.open(self.object_refs_dir, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            return name, hashlib.sha256(payload).hexdigest()
        finally:
            Path(temp_name).unlink(missing_ok=True)

    def reset_objects(self) -> dict[str, Any]:
        """Explicitly clear persisted global instances, events, and tracking checkpoints."""
        self.ensure_initialized()
        now = time.time_ns()
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                deleted = conn.execute("DELETE FROM global_instances").rowcount
                conn.execute("DELETE FROM object_events")
                if self.split:
                    conn.execute("DELETE FROM tracking_checkpoint")
                conn.execute(
                    "UPDATE world_meta SET instance_revision = instance_revision + 1, updated_at_ns = ? WHERE id = 1",
                    (now,),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        if self.split and self.object_refs_dir.is_dir():
            for child in self.object_refs_dir.iterdir():
                if child.is_file():
                    child.unlink(missing_ok=True)
        return {"cleared_instances": int(deleted or 0), "object_db": str(self.path)}

    def reset_snapshots(self) -> dict[str, Any]:
        """Explicitly clear anchor plans and snapshot records in snapshot.db."""
        self.ensure_initialized()
        with closing(self._connect_rw(snapshot=True)) as conn:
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
        return {
            "cleared_anchor_views": int(views or 0),
            "cleared_snapshots": int(snaps or 0),
            "snapshot_db": str(self.snapshot_path),
        }

    def prune_object_refs(self, *, retain_seconds: float = 30.0) -> None:
        """Reclaim old generations after in-flight readers have had time to open them."""
        if not self.object_refs_dir.is_dir():
            return
        with closing(self._connect_ro()) as conn:
            row = conn.execute("SELECT payload_path FROM tracking_checkpoint WHERE id=1").fetchone()
        active = Path(row[0]).name if row and row[0] else None
        cutoff = time.time() - retain_seconds
        for path in self.object_refs_dir.glob("gen_*.bin"):
            if path.name != active and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)

    def load_tracking_checkpoint(self, *, map_id: str, grid_sha256: str,
                                 camera_config: dict[str, Any] | None = None) -> bytes | None:
        """Reject stale object galleries when the SLAM map or calibration differs."""
        if not self.split or not self.path.is_file():
            return None
        with closing(self._connect_ro()) as conn:
            row = conn.execute("SELECT * FROM tracking_checkpoint WHERE id=1").fetchone()
            if row is None:
                return None
            if row["map_id"] != map_id or row["grid_sha256"] != grid_sha256:
                raise ValueError("Saved object references belong to a different SLAM map; use --reset-objects")
            camera_text = row["camera_json"]
            if camera_text is None:
                legacy_meta = conn.execute("SELECT camera_json FROM world_meta WHERE id=1").fetchone()
                camera_text = legacy_meta[0] if legacy_meta else None
            saved_camera = json.loads(camera_text) if camera_text else None
            if camera_config is not None and not _calibration_compatible(saved_camera, camera_config):
                raise ValueError("Saved object references use different camera calibration; use --reset-objects")
            if row["payload_path"]:
                path = self.object_refs_dir / Path(row["payload_path"]).name
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != row["payload_sha256"]:
                    raise ValueError(f"Object reference checkpoint checksum mismatch: {path}")
                return payload
            return bytes(row["payload"])

    def read_present_centers(self) -> dict[int, tuple[float, float, float]]:
        if not self.path.is_file():
            return {}
        with closing(self._connect_ro()) as conn:
            rows = conn.execute("""SELECT global_id, min_x, min_y, min_z, max_x, max_y, max_z
                FROM global_instances WHERE state='present'""").fetchall()
        return {int(row["global_id"]): tuple((float(row[lo]) + float(row[hi])) * 0.5
                for lo, hi in (("min_x", "max_x"), ("min_y", "max_y"), ("min_z", "max_z")))
                for row in rows}

    def read_planning_inputs(
        self,
        *,
        states: Sequence[str] = ("present",),
    ) -> dict[str, Any]:
        """Read grid + 3D objects + live camera config in a single consistent WAL read transaction."""
        allowed = tuple(states)
        placeholders = ",".join("?" for _ in allowed)
        with closing(self._connect_ro()) as conn:
            conn.execute("BEGIN")
            try:
                meta = conn.execute("SELECT * FROM world_meta WHERE id = 1").fetchone()
                grid = conn.execute("SELECT * FROM grid_map WHERE id = 1").fetchone()
                if grid is None:
                    raise ValueError("object.db has no 2D grid_map yet; wait for ROS2 /map or import a map")
                inst_rows = conn.execute(
                    f"""SELECT global_id, state, min_x, min_y, min_z, max_x, max_y, max_z, obb_corners_json
                        FROM global_instances
                        WHERE state IN ({placeholders})
                        ORDER BY global_id""",
                    allowed,
                ).fetchall()
                event_id = int(conn.execute("SELECT COALESCE(MAX(event_id),0) FROM object_events").fetchone()[0]) if self.split else 0
            finally:
                conn.execute("COMMIT")

        objects = []
        for r in inst_rows:
            lower = [float(r["min_x"]), float(r["min_y"]), float(r["min_z"])]
            upper = [float(r["max_x"]), float(r["max_y"]), float(r["max_z"])]
            center = [(lo + hi) * 0.5 for lo, hi in zip(lower, upper)]
            obj: dict[str, Any] = {
                "id": f"global-{int(r['global_id'])}",
                "position": center,
                "aabb": {"min": lower, "max": upper},
            }
            if r["obb_corners_json"]:
                obj["obb"] = {"corners_map": json.loads(r["obb_corners_json"])}
            objects.append(obj)

        map_id = meta["map_id"] or grid["map_id"] or "slam_map"
        scene = {
            "name": str(map_id),
            "grid": {
                "rows": str(grid["rows_text"]).split("\n"),
                "resolution": float(grid["resolution"]),
                "origin": [float(grid["origin_x"]), float(grid["origin_y"])],
            },
            "objects": objects,
        }
        camera_cfg = json.loads(meta["camera_json"]) if meta and meta["camera_json"] else None
        return {
            "scene": scene,
            "map_id": map_id,
            "grid_revision": int(grid["revision"]),
            "instance_revision": int(meta["instance_revision"]) if meta else 0,
            "event_id": event_id,
            "camera_config": camera_cfg,
        }

    def publish_anchor_plan(
        self,
        plan_result: dict[str, Any],
        *,
        grid_revision_used: int,
        instance_revision_used: int,
        map_id: str | None = None,
        source_scene: dict[str, Any] | None = None,
        source_camera_config: dict[str, Any] | None = None,
        source_event_id: int | None = None,
        inherit_xy_tol_m: float = 0.05,
        inherit_yaw_tol_deg: float = 3.0,
    ) -> dict[str, Any]:
        """Publish a new anchor skeleton into SQLite, inheriting snapshots at unchanged poses."""
        self.ensure_initialized(map_id=map_id)
        plan_text = json.dumps(plan_result, ensure_ascii=False, sort_keys=True)
        plan_sha = hashlib.sha256(plan_text.encode("utf-8")).hexdigest()
        now = time.time_ns()
        latest_event_id = 0
        grid_sha = None
        camera_sha = None
        camera_json_raw = None
        if self.split:
            current_inputs = self.read_planning_inputs(states=("present",)) if source_scene is not None else None
            with closing(self._connect_ro()) as object_conn:
                latest_event_id = int(object_conn.execute("SELECT COALESCE(MAX(event_id),0) FROM object_events").fetchone()[0])
                grid_row = object_conn.execute("SELECT content_sha256 FROM grid_map WHERE id=1").fetchone()
                camera_row = object_conn.execute("SELECT camera_json FROM world_meta WHERE id=1").fetchone()
                revisions = object_conn.execute("SELECT grid_revision, instance_revision FROM world_meta WHERE id=1").fetchone()
                if current_inputs is None:
                    if (int(revisions["grid_revision"]) != int(grid_revision_used) or
                            int(revisions["instance_revision"]) != int(instance_revision_used)):
                        raise RuntimeError("Object map changed during anchor planning; recompute against the latest revision")
                elif (not _planning_scene_compatible(source_scene, current_inputs["scene"]) or
                      not _calibration_compatible(source_camera_config, current_inputs["camera_config"]) or
                      (source_event_id is not None and latest_event_id != source_event_id)):
                    raise RuntimeError("Planning scene changed materially; recompute against the latest map")
                if source_event_id is not None:
                    latest_event_id = source_event_id  # Replay any events committed before the snapshot transaction.
                grid_sha = grid_row[0] if grid_row else None
                camera_json_raw = camera_row[0] if camera_row else None
                camera_sha = hashlib.sha256(camera_json_raw.encode()).hexdigest() if camera_json_raw else None

        with closing(self._connect_rw(snapshot=self.split)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                meta = conn.execute("SELECT revision AS plan_revision, map_id FROM snapshot_meta WHERE id = 1" if self.split else
                                    "SELECT plan_revision, map_id FROM world_meta WHERE id = 1").fetchone()
                new_rev = int(meta["plan_revision"]) + 1
                effective_map_id = map_id or meta["map_id"]

                old_plan = conn.execute("SELECT map_id, plan_json FROM anchor_plan_meta WHERE id=1").fetchone()
                previous_result = json.loads(old_plan["plan_json"]) if old_plan else {}
                can_inherit = (not self.split or (old_plan is not None and old_plan["map_id"] == effective_map_id
                    and (previous_result.get("grid_sha256") or previous_result.get("map_sha256")) ==
                        (plan_result.get("grid_sha256") or plan_result.get("map_sha256"))
                    and _calibration_compatible(previous_result.get("camera_config"), plan_result.get("camera_config"))
                    and previous_result.get("robot_sha256") == plan_result.get("robot_sha256")))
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
                       (id, plan_revision, map_id, plan_sha256, grid_revision_used, instance_revision_used,
                        anchor_count, photo_count, covered_object_ids_json, uncovered_object_ids_json,
                        plan_json, created_at_ns)
                       VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        new_rev,
                        effective_map_id,
                        plan_sha,
                        int(grid_revision_used),
                        int(instance_revision_used),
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
                if self.split:
                    conn.execute("UPDATE snapshot_meta SET revision=?, map_id=?, committed_at_ns=? WHERE id=1",
                                 (new_rev, effective_map_id, now))
                    conn.execute("UPDATE snapshot_control SET applied_event_id=?, grid_sha256=?, calibration_sha256=?, calibration_json=? WHERE id=1",
                                 (latest_event_id, grid_sha, camera_sha, camera_json_raw))
                else:
                    conn.execute("UPDATE world_meta SET plan_revision = ?, updated_at_ns = ? WHERE id = 1",
                                 (new_rev, now))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        # Best-effort cleanup of old plan_r* directories outside DB transaction
        for child in self.snapshots_dir.glob("plan_r*"):
            if child.name != f"plan_r{new_rev:04d}":
                shutil.rmtree(child, ignore_errors=True)

        return {
            "plan_revision": new_rev,
            "plan_sha256": plan_sha,
            "anchor_count": int(plan_result.get("anchor_count", 0)),
            "photo_count": int(plan_result.get("photo_count", 0)),
            "inherited_views": inherited_count,
        }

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
        if frame.T_map_base is None:
            raise ValueError("RGBDFrame requires T_map_base to record an anchor snapshot")
        T_base = as_rigid_transform(frame.T_map_base, "T_map_base")
        T_cam = as_rigid_transform(frame.T_map_camera, "T_map_camera")
        bx, by, byaw = base_xy_yaw_from_transform(T_base)

        rgb = np.asarray(frame.rgb, dtype=np.uint8)
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        h, w = int(frame.intrinsics.height), int(frame.intrinsics.width)
        if rgb.shape != (h, w, 3) or depth.shape != (h, w):
            raise ValueError(f"Frame array shape mismatch against intrinsics {w}x{h}")
        if not np.any(np.isfinite(depth) & (depth > 0.0)):
            raise ValueError("Depth image contains no positive finite values")

        with closing(self._connect_ro(snapshot=self.split)) as ro:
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

        # Encode files into an immutable generation directory BEFORE taking the write lock
        gen_name = f"gen_{int(frame.timestamp_ns)}_{uuid.uuid4().hex[:8]}"
        rel_dir = Path(f"plan_r{plan_rev:04d}") / f"station_{int(station_index):04d}" / f"yaw_{int(yaw_index):03d}" / gen_name
        abs_dir = self.snapshots_dir / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = abs_dir / "rgb.png"
        depth_path = abs_dir / "depth_m.npy"
        try:
            ok, png_buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise OSError("Failed to encode RGB PNG")
            png_bytes = png_buf.tobytes()
            rgb_path.write_bytes(png_bytes)
            np.save(depth_path, depth, allow_pickle=False)
            rgb_sha = hashlib.sha256(png_bytes).hexdigest()
        except Exception:
            shutil.rmtree(abs_dir, ignore_errors=True)
            raise

        intr_json = json.dumps(frame.intrinsics.to_dict())
        t_cam_json = json.dumps(T_cam.tolist())
        t_base_json = json.dumps(T_base.tolist())
        now = time.time_ns()
        obsolete_dir: Path | None = None

        try:
            with closing(self._connect_rw(snapshot=self.split)) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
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
                    if not self.split:
                        conn.execute("UPDATE world_meta SET updated_at_ns = ? WHERE id = 1", (now,))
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
        with closing(self._connect_rw(snapshot=self.split)) as conn:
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
                if changed and not self.split:
                    conn.execute("UPDATE world_meta SET updated_at_ns = ? WHERE id = 1", (now,))
                conn.execute("COMMIT")
                return changed
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reconcile_object_events(self) -> int:
        """Apply committed object changes to the snapshot map, resuming after crashes.

        The conservative policy stales all fresh views on object presence changes;
        the frame-level maintainer may narrow this further using frustum geometry.
        """
        if not self.split or not self.path.is_file() or not self.snapshot_path.is_file():
            return 0
        with closing(self._connect_ro()) as source:
            newest = int(source.execute("SELECT COALESCE(MAX(event_id),0) FROM object_events").fetchone()[0])
            grid_row = source.execute("SELECT content_sha256 FROM grid_map WHERE id=1").fetchone()
            camera_row = source.execute("SELECT camera_json FROM world_meta WHERE id=1").fetchone()
            grid_sha = grid_row[0] if grid_row else None
            camera_json_raw = camera_row[0] if camera_row else None
            camera_sha = hashlib.sha256(camera_json_raw.encode()).hexdigest() if camera_json_raw else None
            current_objects = [{"id": f"global-{int(r['global_id'])}", "aabb": {
                "min": [float(r[k]) for k in ("min_x", "min_y", "min_z")],
                "max": [float(r[k]) for k in ("max_x", "max_y", "max_z")]}}
                for r in source.execute("SELECT global_id, min_x, min_y, min_z, max_x, max_y, max_z "
                                        "FROM global_instances WHERE state='present'")]
        with closing(self._connect_rw(snapshot=True)) as sink:
            sink.execute("BEGIN IMMEDIATE")
            try:
                state = sink.execute("SELECT * FROM snapshot_control WHERE id=1").fetchone()
                previous = int(state["applied_event_id"])
                plan = sink.execute("SELECT plan_json FROM anchor_plan_meta WHERE id=1").fetchone()
                if plan is None:
                    sink.execute("UPDATE snapshot_control SET applied_event_id=?, grid_sha256=?, calibration_sha256=?, calibration_json=? WHERE id=1",
                                 (newest, grid_sha, camera_sha, camera_json_raw))
                    sink.execute("COMMIT")
                    return 0
                reason = None
                old_camera = json.loads(state["calibration_json"]) if state["calibration_json"] else None
                new_camera = json.loads(camera_json_raw) if camera_json_raw else None
                if state["grid_sha256"] != grid_sha or not _calibration_compatible(old_camera, new_camera):
                    reason = "map_or_calibration_changed"
                elif newest > previous:
                    reason = "object_map_changed"
                elif "source_objects" in json.loads(plan["plan_json"]):
                    if not _object_bounds_compatible(json.loads(plan["plan_json"])["source_objects"], current_objects):
                        reason = "object_geometry_changed"
                changed = 0
                if reason:
                    changed = sink.execute("UPDATE anchor_views SET status='stale', stale_reason=?, updated_at_ns=? WHERE status='fresh'",
                                           (reason, time.time_ns())).rowcount
                sink.execute("UPDATE snapshot_control SET applied_event_id=?, grid_sha256=?, calibration_sha256=?, calibration_json=? WHERE id=1",
                             (newest, grid_sha, camera_sha, camera_json_raw))
                sink.execute("COMMIT")
                return changed
            except Exception:
                sink.execute("ROLLBACK")
                raise

    @contextmanager
    def pin_snapshots_for_search(
        self,
        *,
        only_views: Sequence[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]]:
        """Pin a coherent read-only view of snapshots using hardlinks without holding DB locks during VLM inference."""
        filter_set = {(int(s), int(y)) for s, y in only_views} if only_views is not None else None
        with closing(self._connect_ro(snapshot=self.split)) as conn:
            conn.execute("BEGIN")
            try:
                wmeta = conn.execute("SELECT * FROM snapshot_meta WHERE id = 1" if self.split else
                                     "SELECT * FROM world_meta WHERE id = 1").fetchone()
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
        with closing(self._connect_ro(snapshot=self.split)) as conn:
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

    def validate_active_plan(self, *, live_map_id: str | None = None,
                             live_grid_sha256: str | None = None) -> None:
        """Guard physical navigation against a plan from another SLAM map."""
        if not self.split:
            return
        with closing(self._connect_ro()) as objects:
            world = objects.execute("SELECT map_id FROM world_meta WHERE id=1").fetchone()
            grid = objects.execute("SELECT map_id, content_sha256 FROM grid_map WHERE id=1").fetchone()
        with closing(self._connect_ro(snapshot=True)) as snapshots:
            plan = snapshots.execute("SELECT map_id FROM anchor_plan_meta WHERE id=1").fetchone()
            control = snapshots.execute("SELECT grid_sha256 FROM snapshot_control WHERE id=1").fetchone()
        if plan is None or grid is None or control is None:
            raise ValueError("No valid anchor plan for the current map")
        map_id = world["map_id"] if world else grid["map_id"]
        if plan["map_id"] != map_id or grid["map_id"] != map_id:
            raise ValueError("Anchor plan belongs to a different SLAM map; run plan-anchors")
        if control["grid_sha256"] != grid["content_sha256"]:
            raise ValueError("Occupancy grid changed since anchor planning; run plan-anchors")
        if live_map_id is not None and live_map_id != map_id:
            raise ValueError("RobotAdapter is localized in a different map")
        if live_grid_sha256 is not None and live_grid_sha256 != grid["content_sha256"]:
            raise ValueError("RobotAdapter grid differs from the planned grid")

    def get_world_summary(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "initialized": False,
                "db_path": str(self.path),
                "snapshot_db_path": str(self.snapshot_path),
                "has_grid": False,
                "present_objects": 0,
                "plan_revision": 0,
                "anchor_views": {"total": 0, "fresh": 0, "stale": 0, "unvisited": 0},
            }
        with closing(self._connect_ro()) as conn:
            conn.execute("BEGIN")
            try:
                wmeta = conn.execute("SELECT * FROM world_meta WHERE id = 1").fetchone()
                grid = conn.execute(
                    "SELECT map_id, revision, width, height, resolution, origin_x, origin_y FROM grid_map WHERE id = 1"
                ).fetchone()
                obj_counts = dict(
                    conn.execute("SELECT state, COUNT(*) FROM global_instances GROUP BY state").fetchall()
                )
                if self.split:
                    pmeta = None
                    view_counts = {}
                else:
                    pmeta = conn.execute(
                        "SELECT plan_revision, anchor_count, photo_count FROM anchor_plan_meta WHERE id = 1"
                    ).fetchone()
                    view_counts = dict(conn.execute(
                        "SELECT status, COUNT(*) FROM anchor_views GROUP BY status").fetchall())
            finally:
                conn.execute("COMMIT")

        if self.split and self.snapshot_path.is_file():
            with closing(self._connect_ro(snapshot=True)) as conn:
                conn.execute("BEGIN")
                try:
                    pmeta = conn.execute("SELECT plan_revision, anchor_count, photo_count FROM anchor_plan_meta WHERE id=1").fetchone()
                    view_counts = dict(conn.execute("SELECT status, COUNT(*) FROM anchor_views GROUP BY status").fetchall())
                finally:
                    conn.execute("COMMIT")

        fresh = int(view_counts.get("fresh", 0))
        stale = int(view_counts.get("stale", 0))
        unvisited = int(view_counts.get("unvisited", 0))
        return {
            "initialized": True,
            "db_path": str(self.path),
            "snapshot_db_path": str(self.snapshot_path),
            "session_id": wmeta["session_id"] if wmeta else None,
            "map_id": wmeta["map_id"] if wmeta else None,
            "grid_revision": int(wmeta["grid_revision"]) if wmeta else 0,
            "instance_revision": int(wmeta["instance_revision"]) if wmeta else 0,
            "plan_revision": int(pmeta["plan_revision"]) if pmeta else 0,
            "has_grid": grid is not None,
            "grid": (
                {
                    "width": int(grid["width"]),
                    "height": int(grid["height"]),
                    "resolution": float(grid["resolution"]),
                    "origin": [float(grid["origin_x"]), float(grid["origin_y"])],
                }
                if grid is not None
                else None
            ),
            "objects_by_state": {k: int(v) for k, v in obj_counts.items()},
            "present_objects": int(obj_counts.get("present", 0)),
            "anchor_plan": (
                {
                    "plan_revision": int(pmeta["plan_revision"]),
                    "anchor_count": int(pmeta["anchor_count"]),
                    "photo_count": int(pmeta["photo_count"]),
                }
                if pmeta is not None
                else None
            ),
            "anchor_views": {
                "total": fresh + stale + unvisited,
                "fresh": fresh,
                "stale": stale,
                "unvisited": unvisited,
            },
        }


class WorldFastWriter:
    """Asynchronous background writer for the Fast System.

    - Coalesces high-frequency instance/grid updates into single-slot latest state.
    - Processes snapshot captures and stale-marking events reliably in FIFO order.
    - Holds a session `.writer.lock` to prevent overlapping Fast System daemons.
    """

    def __init__(
        self,
        db: WorldDatabase,
        *,
        states: Sequence[str] = ("present",),
        map_id: str | None = None,
        reset_instances_on_start: bool = True,
    ):
        self.db = db
        self.states = tuple(states)
        self.map_id = map_id
        self._reset_on_start = reset_instances_on_start
        self._cond = threading.Condition()
        self._ready = threading.Event()
        self._pending_grid: GridData | None = None
        self._pending_instances: tuple[dict[str, Any], str | None, dict[str, Any] | None] | None = None
        self._events: deque[tuple[str, Any]] = deque()
        self._closing = False
        self._error: Exception | None = None
        self.session_id: str = ""
        self._thread = threading.Thread(target=self._loop, name="world-fast-writer", daemon=True)
        self._thread.start()
        self._ready.wait()
        self.check()

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"WorldFastWriter failed: {self._error}") from self._error

    def submit_grid(self, grid: GridData) -> None:
        self.check()
        with self._cond:
            self._pending_grid = grid
            self._cond.notify()

    def submit_instances(
        self,
        tracking_snapshot: dict[str, Any],
        *,
        map_id: str | None = None,
        camera_config: dict[str, Any] | None = None,
        checkpoint_blob: bytes | None = None,
    ) -> None:
        self.check()
        with self._cond:
            self._pending_instances = (tracking_snapshot, map_id or self.map_id, camera_config, checkpoint_blob)
            self._cond.notify()

    def enqueue_snapshot(
        self,
        station_index: int,
        yaw_index: int,
        visit_id: str,
        frame: RGBDFrame,
        *,
        xy_tol_m: float = 0.10,
        yaw_tol_deg: float = 10.0,
    ) -> None:
        self.check()
        with self._cond:
            self._events.append(("snapshot", (station_index, yaw_index, visit_id, frame, xy_tol_m, yaw_tol_deg)))
            self._cond.notify()

    def enqueue_stale_marks(self, marks: Sequence[tuple[int, int, str]]) -> None:
        if not marks:
            return
        self.check()
        with self._cond:
            self._events.append(("stale", list(marks)))
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify()
        self._thread.join(timeout=10.0)
        self.check()

    def _loop(self) -> None:
        try:
            self.db.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.db.path.with_name(self.db.path.name + ".writer.lock")
            with lock_path.open("a+b") as lock_file:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f"Another Fast System writer is already active on {self.db.path}") from exc

                self.session_id = self.db.start_fast_session(
                    map_id=self.map_id,
                    reset_instances=self._reset_on_start,
                )
                if self.db.split:
                    self.db.prune_object_refs()
                last_refs_prune = time.monotonic()
                self._ready.set()

                while True:
                    with self._cond:
                        self._cond.wait_for(
                            lambda: (
                                self._pending_grid is not None
                                or self._pending_instances is not None
                                or bool(self._events)
                                or self._closing
                            )
                        )
                        grid = self._pending_grid
                        self._pending_grid = None
                        inst = self._pending_instances
                        self._pending_instances = None
                        event = self._events.popleft() if self._events else None
                        done = self._closing and grid is None and inst is None and event is None

                    if done:
                        break
                    if grid is not None:
                        self.db.upsert_grid(grid)
                    if inst is not None:
                        snap, mid, cam_cfg, checkpoint_blob = inst
                        self.db.publish_instances(
                            snap, states=self.states, map_id=mid, camera_config=cam_cfg,
                            checkpoint_blob=checkpoint_blob,
                        )
                        if self.db.split and time.monotonic() - last_refs_prune >= 30:
                            self.db.prune_object_refs()
                            last_refs_prune = time.monotonic()
                    if event is not None:
                        kind, payload = event
                        if kind == "snapshot":
                            si, yi, vid, frm, xy_tol, yaw_tol = payload
                            try:
                                res = self.db.record_snapshot(
                                    si, yi, vid, frm, xy_tol_m=xy_tol, yaw_tol_deg=yaw_tol
                                )
                                if res in ("first", "last"):
                                    print(
                                        f"[snapshot_map] captured ({si}, {yi}) -> {res} visit={vid[:8]}",
                                        flush=True,
                                    )
                            except ValueError as exc:
                                print(f"[snapshot_map] skipped ({si}, {yi}): {exc}", flush=True)
                        elif kind == "stale":
                            n = self.db.mark_views_stale(payload)
                            if n > 0:
                                print(f"[snapshot_map] marked {n} anchor view(s) stale", flush=True)
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()
