"""SQLite persistence and read contracts for the object map."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Sequence
import uuid

from falhv2.robot_adapter.models import GridData
from falhv2.map_maintainer.storage.sqlite_common import (
    SCHEMA_VERSION, VALID_INSTANCE_STATES, _DDL, _instance_to_row,
)


class ObjectMapStore:

    def __init__(self, object_db_path: str | Path):
        self.path = Path(object_db_path).expanduser().resolve()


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
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                conn.execute("""INSERT OR IGNORE INTO world_meta
                    (id, session_id, map_id, coordinate_frame, updated_at_ns)
                    VALUES (1, ?, ?, 'map', ?)""", (sid, map_id, now))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise


    def start_fast_session(self, session_id: str | None = None,
                           map_id: str | None = None, reset_instances: bool = False) -> str:
        sid = session_id or uuid.uuid4().hex
        now = time.time_ns()
        self.ensure_initialized(session_id=sid, map_id=map_id)
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if reset_instances:
                    conn.execute("DELETE FROM global_instances")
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
    ) -> int:
        """Replace the complete current object map and emit material-change events.

        The algorithm must merge old and new objects before calling this method.
        Objects omitted from the submitted snapshot are removed from object.db.
        """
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
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                previous = {int(r["global_id"]): (str(r["state"]), tuple(float(r[k]) for k in
                    ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z"))) for r in conn.execute(
                    "SELECT global_id, state, min_x, min_y, min_z, max_x, max_y, max_z FROM global_instances")}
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
                rev = int(conn.execute("SELECT instance_revision FROM world_meta WHERE id = 1").fetchone()[0])
                current = {int(r[0]): (str(r[1]), tuple(float(v) for v in r[2:8])) for r in rows}
                changed = sorted(k for k in previous.keys() | current.keys()
                    if k not in previous or k not in current or previous[k][0] != current[k][0]
                    or any(abs(a - b) > 0.10 for a, b in zip(previous[k][1], current[k][1])))
                if changed:
                    conn.execute("""INSERT INTO object_events
                        (instance_revision, change_kind, object_ids_json, created_at_ns)
                        VALUES (?, 'object_map', ?, ?)""", (rev, json.dumps(changed), now))
                conn.execute("COMMIT")
                return rev
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reset_objects(self) -> dict[str, Any]:
        """Explicitly clear saved objects and change events."""
        self.ensure_initialized()
        now = time.time_ns()
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                deleted = conn.execute("DELETE FROM global_instances").rowcount
                conn.execute("DELETE FROM object_events")
                conn.execute(
                    "UPDATE world_meta SET instance_revision = instance_revision + 1, updated_at_ns = ? WHERE id = 1",
                    (now,),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return {"cleared_instances": int(deleted or 0), "object_db": str(self.path)}

    def list_instances(self) -> list[dict[str, Any]]:
        """Read saved objects without requiring a grid; useful for startup matching."""
        if not self.path.is_file():
            return []
        with closing(self._connect_ro()) as conn:
            rows = conn.execute("""SELECT global_id, state, min_x, min_y, min_z,
                max_x, max_y, max_z, obb_corners_json, geometry_version
                FROM global_instances ORDER BY global_id""").fetchall()
        result = []
        for row in rows:
            lo = (row["min_x"], row["min_y"], row["min_z"])
            hi = (row["max_x"], row["max_y"], row["max_z"])
            corners = json.loads(row["obb_corners_json"]) if row["obb_corners_json"] else [
                [x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
            ]
            result.append({"id": int(row["global_id"]), "state": str(row["state"]),
                           "corners": corners, "geometry_version": int(row["geometry_version"])})
        return result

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
                event_id = int(conn.execute("SELECT COALESCE(MAX(event_id),0) FROM object_events").fetchone()[0])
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
            map_row = conn.execute("SELECT map_id FROM world_meta WHERE id=1").fetchone()
        return {"initialized": True, "present_objects": int(count),
                "map_id": map_row["map_id"] if map_row else None}
