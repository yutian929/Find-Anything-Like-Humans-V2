"""Bounded read-only point-cloud view of the live instance-map checkpoint."""
from __future__ import annotations

from contextlib import closing
import json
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
                """SELECT s.record_json, a.arrays FROM instance_boxes AS b
                   JOIN track_arrays AS a ON a.id=b.id
                   JOIN track_state AS s ON s.id=b.id
                   WHERE b.state != 'absent' ORDER BY b.id"""
            ).fetchall()
        finally:
            db.execute("COMMIT")
    rows = [blob for record, blob in rows if not json.loads(record).get("box_review_reason")]
    points = []
    clouds = []
    for blob in rows:
        arrays = decode_arrays(blob)
        xyz, rgb = arrays.get("xyz"), arrays.get("rgb")
        if xyz is None or rgb is None or xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
            continue
        if 'interior_xyz' in arrays and 'interior_rgb' in arrays:
            xyz = np.vstack((xyz, arrays['interior_xyz']))
            rgb = np.vstack((rgb, arrays['interior_rgb']))
        if len(xyz):
            clouds.append((xyz, rgb))
    # Keep small objects legible, then divide unused budget across larger surfaces.
    remaining = max_points
    for i, (xyz, rgb) in enumerate(sorted(clouds, key=lambda c: len(c[0]))):
        count = min(len(xyz), max(0, remaining // (len(clouds) - i)))
        remaining -= count
        indices = np.linspace(0, len(xyz) - 1, count, dtype=np.int32)
        for position, color in zip(xyz[indices], rgb[indices]):
            if np.isfinite(position).all():
                points.append([round(float(v), 3) for v in position] + [int(v) for v in color])
    return {"status": "ok", "points": points, "source": path.name,
            "committed_ns": meta[0] if meta else None, "map_id": meta[1] if meta else None}
