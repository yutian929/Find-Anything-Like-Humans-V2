"""SQLite persistence for the object map."""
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
import msgpack
import zlib
import numpy as np

from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    GridData,
    RGBDFrame,
    as_rigid_transform,
    base_xy_yaw_from_transform,
)

from falhv2.map_maintainer.storage.sqlite_common import (
    SCHEMA_VERSION, VALID_INSTANCE_STATES, VALID_VIEW_STATUSES, _DDL,
    _instance_to_row, _link_or_copy, _calibration_compatible,
    _planning_scene_compatible, _object_bounds_compatible,
)


CHECKPOINT_VERSION = 2


class ObjectMapStore:

    def __init__(self, object_db_path: str | Path, object_refs_dir: str | Path | None = None):
        self.path = Path(object_db_path).expanduser().resolve()
        self.object_refs_dir = (Path(object_refs_dir).expanduser().resolve()
                                if object_refs_dir is not None else self.path.parent / "object_refs")
        self.split = True


    def _connect_rw(self, timeout: float = 10.0) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower()
        if mode != "wal":
            conn.close()
            raise RuntimeError(f"Could not enable WAL mode on {self.path} (got {mode})")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        return conn


    def _connect_ro(self, timeout: float = 5.0) -> sqlite3.Connection:
        if not self.path.is_file():
            raise FileNotFoundError(f"Object database does not exist yet: {self.path}")
        conn = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True,
                               timeout=timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        return conn


    def ensure_initialized(self, session_id: str | None = None, map_id: str | None = None) -> None:
        now = time.time_ns()
        sid = session_id or uuid.uuid4().hex
        object_tables = {"world_meta", "grid_map", "global_instances"}
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _DDL.split(";"):
                    statement = stmt.strip()
                    if any(statement.startswith(f"CREATE TABLE IF NOT EXISTS {name} ") for name in object_tables):
                        conn.execute(statement)
                conn.execute("""CREATE TABLE IF NOT EXISTS object_events
                    (event_id INTEGER PRIMARY KEY AUTOINCREMENT, instance_revision INTEGER NOT NULL,
                     change_kind TEXT NOT NULL, object_ids_json TEXT NOT NULL, created_at_ns INTEGER NOT NULL)""")
                conn.execute("""CREATE TABLE IF NOT EXISTS tracking_checkpoint
                    (id INTEGER PRIMARY KEY CHECK (id=1), instance_revision INTEGER NOT NULL,
                     map_id TEXT, grid_sha256 TEXT, camera_sha256 TEXT,
                     camera_json TEXT, payload BLOB NOT NULL, payload_path TEXT,
                     payload_sha256 TEXT, created_at_ns INTEGER NOT NULL)""")
                columns = {row[1] for row in conn.execute("PRAGMA table_info(tracking_checkpoint)")}
                for name, kind in (("camera_json", "TEXT"), ("payload_path", "TEXT"),
                                   ("payload_sha256", "TEXT")):
                    if name not in columns:
                        conn.execute(f"ALTER TABLE tracking_checkpoint ADD COLUMN {name} {kind}")
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                conn.execute("""INSERT OR IGNORE INTO world_meta
                    (id, session_id, map_id, coordinate_frame, updated_at_ns)
                    VALUES (1, ?, ?, 'map', ?)""", (sid, map_id, now))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise


    def start_fast_session(self, session_id: str | None = None,
                           map_id: str | None = None, reset_instances: bool = True) -> str:
        sid = session_id or uuid.uuid4().hex
        now = time.time_ns()
        self.ensure_initialized(session_id=sid, map_id=map_id)
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if reset_instances:
                    conn.execute("DELETE FROM global_instances")
                    conn.execute("DELETE FROM tracking_checkpoint")
                    conn.execute("""UPDATE world_meta SET session_id=?, map_id=COALESCE(?,map_id),
                        instance_revision=0, updated_at_ns=? WHERE id=1""", (sid, map_id, now))
                else:
                    conn.execute("UPDATE world_meta SET session_id=?, updated_at_ns=? WHERE id=1", (sid, now))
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


    def get_world_summary(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"initialized": False, "present_objects": 0}
        with closing(self._connect_ro()) as conn:
            count = conn.execute("SELECT COUNT(*) FROM global_instances WHERE state='present'").fetchone()[0]
        return {"initialized": True, "present_objects": int(count)}


def _pack_array(arr: np.ndarray | None) -> dict[str, Any] | None:
    if arr is None:
        return None
    contiguous = np.ascontiguousarray(arr)
    return {
        "__nd__": True,
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "data": contiguous.tobytes(),
    }


def _unpack_array(obj: Any) -> np.ndarray | None:
    if obj is None:
        return None
    return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(tuple(obj["shape"])).copy()


def _pack_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if isinstance(val, np.ndarray):
        return _pack_array(val)
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple)):
        return [_pack_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _pack_value(v) for k, v in val.items()}
    if hasattr(val, "center") and hasattr(val, "axes") and hasattr(val, "extent"):
        return _pack_obb(val)
    if hasattr(val, "points_world") and hasattr(val, "camera_world"):
        return _pack_ref(val)
    return str(val)


def _unpack_value(val: Any) -> Any:
    if isinstance(val, dict):
        if val.get("__nd__"):
            return _unpack_array(val)
        return {k: _unpack_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_unpack_value(v) for v in val]
    return val


def _pack_obb(obb: Any) -> dict[str, Any] | None:
    if obb is None:
        return None
    return {
        "center": _pack_array(np.asarray(obb.center, dtype=np.float32)),
        "axes": _pack_array(np.asarray(obb.axes, dtype=np.float32)),
        "extent": _pack_array(np.asarray(obb.extent, dtype=np.float32)),
    }


def _unpack_obb(data: dict[str, Any] | None) -> Any:
    if data is None:
        return None
    from falhv2.map_maintainer.object_map.tracking.instance_manager import OBB
    return OBB(
        center=_unpack_array(data["center"]),
        axes=_unpack_array(data["axes"]),
        extent=_unpack_array(data["extent"]),
    )


def _pack_ref(ref: Any) -> dict[str, Any] | None:
    if ref is None:
        return None
    return {
        "feature": _pack_array(ref.feature),
        "points_world": _pack_array(ref.points_world),
        "camera_world": _pack_array(ref.camera_world),
        "quality": float(ref.quality),
        "qualified": bool(ref.qualified),
        "point_rgb": _pack_array(ref.point_rgb),
        "source_frame_id": None if ref.source_frame_id is None else int(ref.source_frame_id),
        "source_timestamp_ns": None if ref.source_timestamp_ns is None else int(ref.source_timestamp_ns),
        "bbox_world": _pack_obb(ref.bbox_world),
        "truncated": None if ref.truncated is None else bool(ref.truncated),
        "metrics": _pack_value(ref.metrics),
    }


def _unpack_ref(data: dict[str, Any] | None) -> Any:
    if data is None:
        return None
    from falhv2.map_maintainer.object_map.tracking.instance_manager import ReferenceView
    return ReferenceView(
        feature=_unpack_array(data["feature"]),
        points_world=_unpack_array(data["points_world"]),
        camera_world=_unpack_array(data["camera_world"]),
        quality=float(data["quality"]),
        qualified=bool(data.get("qualified", False)),
        point_rgb=_unpack_array(data.get("point_rgb")),
        source_frame_id=data.get("source_frame_id"),
        source_timestamp_ns=data.get("source_timestamp_ns"),
        bbox_world=_unpack_obb(data.get("bbox_world")),
        truncated=data.get("truncated"),
        metrics=_unpack_value(data.get("metrics") or {}),
    )


def _pack_global(inst: Any) -> dict[str, Any]:
    return {
        "global_id": int(inst.global_id),
        "candidate_id": int(inst.candidate_id),
        "registered_ns": int(inst.registered_ns),
        "bbox": _pack_obb(inst.bbox),
        "references": [_pack_ref(r) for r in inst.references],
        "position_state": str(inst.position_state),
        "visibility": str(inst.visibility),
        "last_check_ns": int(inst.last_check_ns),
        "last_confirmed_ns": int(inst.last_confirmed_ns),
        "last_detection_ns": int(inst.last_detection_ns),
        "negative_count": int(inst.negative_count),
        "last_negative_ns": int(inst.last_negative_ns),
        "geometry_version": int(inst.geometry_version),
        "absent_frame_count": int(inst.absent_frame_count),
        "bbox_truncated": bool(inst.bbox_truncated),
        "pending_reference": _pack_value(inst.pending_reference),
        "display_reference": _pack_ref(inst.display_reference),
        "reference_evidence": _pack_value(inst.reference_evidence),
        "anchor_reference": _pack_ref(inst.anchor_reference),
        "immediate_reference": _pack_ref(inst.immediate_reference),
        "immediate_reference_evidence": _pack_value(inst.immediate_reference_evidence),
    }


def _unpack_global(data: dict[str, Any]) -> Any:
    from falhv2.map_maintainer.object_map.tracking.instance_manager import GlobalInstance
    return GlobalInstance(
        global_id=int(data["global_id"]),
        candidate_id=int(data["candidate_id"]),
        registered_ns=int(data["registered_ns"]),
        bbox=_unpack_obb(data["bbox"]),
        references=[_unpack_ref(r) for r in data.get("references", ())],
        position_state=str(data.get("position_state", "present")),
        visibility=str(data.get("visibility", "insufficient")),
        last_check_ns=int(data.get("last_check_ns", 0)),
        last_confirmed_ns=int(data.get("last_confirmed_ns", 0)),
        last_detection_ns=int(data.get("last_detection_ns", 0)),
        negative_count=int(data.get("negative_count", 0)),
        last_negative_ns=int(data.get("last_negative_ns", 0)),
        geometry_version=int(data.get("geometry_version", 1)),
        absent_frame_count=int(data.get("absent_frame_count", 0)),
        bbox_truncated=bool(data.get("bbox_truncated", False)),
        pending_reference=_unpack_value(data.get("pending_reference")),
        display_reference=_unpack_ref(data.get("display_reference")),
        reference_evidence=_unpack_value(data.get("reference_evidence") or {}),
        anchor_reference=_unpack_ref(data.get("anchor_reference")),
        immediate_reference=_unpack_ref(data.get("immediate_reference")),
        immediate_reference_evidence=_unpack_value(data.get("immediate_reference_evidence") or {}),
    )


def encode_tracker(manager: Any) -> bytes:
    """Serialize tracked global instances into a portable, pickle-free msgpack+zlib blob."""
    payload = {
        "version": CHECKPOINT_VERSION,
        "globals": [_pack_global(inst) for inst in manager.globals.values()],
        "next_global_id": int(manager.next_global_id),
        "next_candidate_id": int(manager.next_candidate_id),
        "identity_step": int(manager._identity_step),
    }
    return zlib.compress(msgpack.packb(payload, use_bin_type=True), level=1)


def restore_tracker(manager: Any, blob: bytes) -> int:
    """Restore tracked global instances from a portable checkpoint blob."""
    data = msgpack.unpackb(zlib.decompress(blob), raw=False)
    if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported object checkpoint version: {data.get('version') if isinstance(data, dict) else type(data)}")
    items = data.get("globals")
    if not isinstance(items, list):
        raise ValueError("Invalid object checkpoint payload")
    globals_map = {}
    for entry in items:
        inst = _unpack_global(entry)
        globals_map[inst.global_id] = inst
    manager.globals = globals_map
    manager.next_global_id = max(int(data["next_global_id"]), max(globals_map, default=0) + 1)
    manager.next_candidate_id = int(data["next_candidate_id"])
    manager._identity_step = int(data["identity_step"])
    return len(globals_map)
