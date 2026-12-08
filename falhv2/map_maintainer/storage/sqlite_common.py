"""Snapshot-map SQLite schema and file helpers."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any

VALID_VIEW_STATUSES = frozenset({"unvisited", "fresh", "stale"})

_DDL = """
CREATE TABLE IF NOT EXISTS snapshot_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    session_id TEXT NOT NULL,
    map_id TEXT,
    coordinate_frame TEXT NOT NULL CHECK (coordinate_frame = 'map'),
    revision INTEGER NOT NULL CHECK (revision >= 0),
    committed_at_ns INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS anchor_plan_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    plan_revision INTEGER NOT NULL CHECK (plan_revision > 0),
    map_id TEXT,
    plan_sha256 TEXT NOT NULL,
    grid_revision_used INTEGER NOT NULL,
    object_revision_used INTEGER NOT NULL,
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
