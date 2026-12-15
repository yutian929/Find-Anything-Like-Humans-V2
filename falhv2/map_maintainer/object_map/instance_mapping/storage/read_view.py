"""Bounded read-only point-cloud view of the live instance-map checkpoint."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np

from .checkpoint import decode_arrays


def read_live_points(path: Path, *, max_points: int = 12000) -> dict:
    """Sample persisted map-frame XYZ/RGB surfaces without touching the writer."""
    path = Path(path)
    if not path.is_file():
        return {"status": "unavailable", "points": [], "source": None, "committed_ns": None}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("PRAGMA busy_timeout=3000")
        db.execute("BEGIN")
        try:
            meta = db.execute("SELECT committed_ns, pose_map_id FROM map_meta WHERE singleton=1").fetchone()
            rows = db.execute(
                """SELECT b.id, a.arrays FROM instance_boxes AS b
                   JOIN track_arrays AS a ON a.id=b.id
                   WHERE b.state != 'absent' ORDER BY b.id"""
            ).fetchall()
        finally:
            db.execute("COMMIT")
    per_object = max(1, min(400, max_points // max(1, len(rows))))
    points = []
    for _, blob in rows:
        arrays = decode_arrays(blob)
        xyz, rgb = arrays.get("xyz"), arrays.get("rgb")
        if xyz is None or rgb is None or xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
            continue
        if 'interior_xyz' in arrays and 'interior_rgb' in arrays:
            xyz = np.vstack((xyz, arrays['interior_xyz']))
            rgb = np.vstack((rgb, arrays['interior_rgb']))
        indices = np.linspace(0, len(xyz) - 1, min(per_object, len(xyz)), dtype=np.int32)
        for position, color in zip(xyz[indices], rgb[indices]):
            if np.isfinite(position).all():
                points.append([round(float(v), 3) for v in position] + [int(v) for v in color])
    return {"status": "ok", "points": points, "source": path.name,
            "committed_ns": meta[0] if meta else None, "map_id": meta[1] if meta else None}
