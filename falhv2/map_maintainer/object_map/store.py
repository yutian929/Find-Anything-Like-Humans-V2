"""Persist only the current category-free 3D boxes in object.db."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import uuid

from .contracts import ObjectMapUpdate


_OBJECT_DDL = """
CREATE TABLE IF NOT EXISTS object_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    session_id TEXT NOT NULL,
    map_id TEXT,
    revision INTEGER NOT NULL DEFAULT 0,
    updated_at_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS object_boxes (
    object_id INTEGER PRIMARY KEY,
    corners_map_json TEXT NOT NULL,
    min_x REAL NOT NULL,
    min_y REAL NOT NULL,
    min_z REAL NOT NULL,
    max_x REAL NOT NULL,
    max_y REAL NOT NULL,
    max_z REAL NOT NULL,
    frame_id INTEGER NOT NULL,
    timestamp_ns INTEGER NOT NULL
);
"""


class ObjectMapStore:
    def __init__(self, object_db_path: str | Path):
        self.path = Path(object_db_path).expanduser().resolve()

    def _connect_rw(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _connect_ro(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_initialized(self, session_id: str | None = None, map_id: str | None = None) -> None:
        with closing(self._connect_rw()) as conn:
            for statement in _OBJECT_DDL.split(";"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute(
                "INSERT OR IGNORE INTO object_meta (id, session_id, map_id, updated_at_ns) VALUES (1, ?, ?, ?)",
                (session_id or uuid.uuid4().hex, map_id, time.time_ns()),
            )

    def start_session(self, map_id: str | None = None) -> str:
        session_id = uuid.uuid4().hex
        self.ensure_initialized(session_id=session_id, map_id=map_id)
        with closing(self._connect_rw()) as conn:
            conn.execute("UPDATE object_meta SET session_id=?, map_id=COALESCE(?, map_id) WHERE id=1",
                         (session_id, map_id))
        return session_id

    def replace_boxes(self, update: ObjectMapUpdate, *, map_id: str | None = None) -> int:
        """Atomically replace the complete current set; IDs are algorithm-owned."""
        self.ensure_initialized(map_id=map_id)
        rows = []
        for box in update["boxes"]:
            corners = [[float(v) for v in point] for point in box["corners_map"]]
            lower = [min(point[axis] for point in corners) for axis in range(3)]
            upper = [max(point[axis] for point in corners) for axis in range(3)]
            rows.append((int(box["id"]), json.dumps(corners), *lower, *upper,
                         int(update["frame_id"]), int(update["timestamp_ns"])))
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM object_boxes")
                conn.executemany(
                    "INSERT INTO object_boxes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows,
                )
                conn.execute(
                    "UPDATE object_meta SET map_id=COALESCE(?, map_id), revision=revision+1, updated_at_ns=? WHERE id=1",
                    (map_id, time.time_ns()),
                )
                revision = conn.execute("SELECT revision FROM object_meta WHERE id=1").fetchone()[0]
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return int(revision)

    def read_boxes(self) -> dict[str, Any]:
        """Read the object-map interface consumed by L4 and the future algorithm."""
        if not self.path.is_file():
            return {"map_id": None, "revision": 0, "boxes": []}
        with closing(self._connect_ro()) as conn:
            # A writer may commit while the planner is reading. Pin the revision and its boxes together.
            conn.execute("BEGIN")
            meta = conn.execute("SELECT map_id, revision FROM object_meta WHERE id=1").fetchone()
            rows = conn.execute(
                "SELECT object_id, corners_map_json FROM object_boxes ORDER BY object_id"
            ).fetchall()
        return {
            "map_id": meta["map_id"],
            "revision": int(meta["revision"]),
            "boxes": [{"id": int(row["object_id"]),
                       "corners_map": json.loads(row["corners_map_json"])} for row in rows],
        }

    def reset_boxes(self) -> dict[str, Any]:
        self.ensure_initialized()
        with closing(self._connect_rw()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            count = conn.execute("DELETE FROM object_boxes").rowcount
            conn.execute("UPDATE object_meta SET revision=revision+1, updated_at_ns=? WHERE id=1",
                         (time.time_ns(),))
            conn.execute("COMMIT")
        return {"cleared_boxes": int(count), "object_db": str(self.path)}

    def get_summary(self) -> dict[str, Any]:
        snapshot = self.read_boxes()
        return {"map_id": snapshot["map_id"], "revision": snapshot["revision"],
                "object_count": len(snapshot["boxes"])}
