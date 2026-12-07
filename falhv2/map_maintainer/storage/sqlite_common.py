"""Shared SQLite schema definitions and serialization helpers."""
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
