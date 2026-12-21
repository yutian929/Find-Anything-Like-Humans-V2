"""Group one measured pose with an anchor, without running the global planner."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import sqlite3
import time
from typing import Any


def validate_options(radius_m: float, yaw_tol_deg: float, new_station: bool, station: int | None) -> None:
    if not math.isfinite(radius_m) or radius_m < 0:
        raise ValueError("--radius-m must be finite and nonnegative")
    if not 0 <= yaw_tol_deg <= 180:
        raise ValueError("--yaw-tol-deg must be between 0 and 180")
    if station is not None and (new_station or station < 0):
        raise ValueError("--station requires a nonnegative ID and cannot be combined with --new")


@dataclass(frozen=True)
class Target:
    action: str
    station_index: int
    yaw_index: int
    position: tuple[float, float]
    yaw_rad: float
    region_id: int
    closest_station: int | None
    distance_m: float | None
    yaw_error_deg: float | None


def match_pose(views: list[sqlite3.Row], pose: tuple[float, float, float], *,
               radius_m: float, yaw_tol_deg: float, new_station: bool, station: int | None) -> Target:
    """Choose XY first, then compare circular headings only at that station."""
    x, y, yaw = pose
    stations = {v["station_index"]: v for v in views}

    def distance(si):
        return math.hypot(stations[si]["pos_x"] - x, stations[si]["pos_y"] - y)

    if station is not None:
        if station not in stations:
            raise ValueError(f"Station {station} does not exist in the active plan")
        if distance(station) > radius_m:
            raise ValueError(f"Station {station} is {distance(station):.3f} m away, outside --radius-m {radius_m}")
    closest = station if station is not None else min(stations, key=lambda s: (distance(s), s), default=None)
    dist = distance(closest) if closest is not None else None
    if new_station or dist is None or dist > radius_m:
        return Target("new_station", max(stations, default=-1) + 1, 0, (x, y), yaw, 0, closest, dist, None)

    headings = {v["yaw_index"]: v for v in views if v["station_index"] == closest}

    def angle(yi):
        return abs(math.remainder(headings[yi]["yaw_rad"] - yaw, math.tau))

    yi = min(headings, key=lambda i: (angle(i), i))
    view = headings[yi]
    pos = (view["pos_x"], view["pos_y"])
    error = math.degrees(angle(yi))
    if error <= yaw_tol_deg + 1e-10:
        return Target("refresh", closest, yi, pos, view["yaw_rad"], view["region_id"], closest, dist, error)
    return Target("new_yaw", closest, max(headings) + 1, pos, yaw, view["region_id"], closest, dist, error)


def read_plan(conn: sqlite3.Connection, grid: dict[str, Any]) -> tuple[int, list[sqlite3.Row]]:
    """Read only the small index for previews and same-direction captures."""
    meta = conn.execute("""
        SELECT s.revision, s.map_id, p.map_id AS plan_map, p.plan_revision, c.grid_sha256
          FROM snapshot_meta s LEFT JOIN anchor_plan_meta p ON s.id=p.id
          LEFT JOIN snapshot_control c ON s.id=c.id WHERE s.id=1
    """).fetchone()
    if not meta:
        raise ValueError("Snapshot store is not initialized")
    if any(m and m != grid["map_id"] for m in (meta["map_id"], meta["plan_map"])):
        raise ValueError("Snapshot plan belongs to a different SLAM map")
    if meta["plan_revision"] is not None and meta["grid_sha256"] != grid["content_sha256"]:
        raise ValueError("Occupancy grid changed since anchor planning. Check the active map.")
    rows = conn.execute("SELECT station_index, yaw_index, pos_x, pos_y, yaw_rad, region_id FROM anchor_views")
    return meta["revision"], rows.fetchall()


def append_view(conn: sqlite3.Connection, target: Target, grid: dict[str, Any], revision: int) -> None:
    """Extend the active skeleton in the same transaction as the first photo."""
    old = conn.execute("SELECT plan_json FROM anchor_plan_meta WHERE id=1").fetchone()
    plan = json.loads(old["plan_json"]) if old else {
        "method": "manual", "scene_name": grid["map_id"], "grid_sha256": grid["content_sha256"],
        "anchors": [], "covered_object_ids": [], "uncovered_object_ids": [],
    }
    anchors = plan.setdefault("anchors", [])
    if target.action == "new_station":
        anchor = {"station_index": target.station_index, "position": list(target.position),
                  "region_id": target.region_id, "observations": [], "source": "manual"}
        anchors.append(anchor)
    else:
        anchor = next((a for a in anchors if a["station_index"] == target.station_index), None)
        if anchor is None:
            raise ValueError("Station missing from plan JSON")
    anchor["observations"].append({"yaw_index": target.yaw_index, "yaw_rad": target.yaw_rad,
                                   "object_ids": [], "source": "manual"})
    plan["anchor_count"] = len(anchors)
    plan["photo_count"] = sum(len(a["observations"]) for a in anchors)
    text = json.dumps(plan, ensure_ascii=False, sort_keys=True)
    sha = hashlib.sha256(text.encode()).hexdigest()
    now = time.time_ns()
    conn.execute("""
        INSERT INTO anchor_plan_meta
            (id, plan_revision, map_id, plan_sha256, grid_revision_used, object_revision_used,
             anchor_count, photo_count, covered_object_ids_json, uncovered_object_ids_json,
             plan_json, created_at_ns)
        VALUES (1, ?, ?, ?, ?, 0, ?, ?, '[]', '[]', ?, ?)
        ON CONFLICT(id) DO UPDATE SET plan_revision=excluded.plan_revision, map_id=excluded.map_id,
            plan_sha256=excluded.plan_sha256, anchor_count=excluded.anchor_count,
            photo_count=excluded.photo_count, plan_json=excluded.plan_json, created_at_ns=excluded.created_at_ns
    """, (revision, grid["map_id"], sha, grid["revision"], plan["anchor_count"], plan["photo_count"], text, now))
    conn.execute("UPDATE snapshot_meta SET revision=?, map_id=?, committed_at_ns=? WHERE id=1",
                 (revision, grid["map_id"], now))
    conn.execute("INSERT OR REPLACE INTO snapshot_control (id, grid_sha256) VALUES (1, ?)", (grid["content_sha256"],))
    # Existing generations are immutable. Their relative paths remain valid across this append.
    conn.execute("UPDATE anchor_views SET plan_revision=?", (revision,))
    conn.execute("UPDATE snapshots SET plan_revision=?", (revision,))
    conn.execute("""
        INSERT INTO anchor_views (station_index, yaw_index, plan_revision, region_id, pos_x, pos_y,
                                  yaw_rad, expected_object_ids_json, status, updated_at_ns)
        VALUES (?, ?, ?, ?, ?, ?, ?, '[]', 'unvisited', ?)
    """, (target.station_index, target.yaw_index, revision, target.region_id, *target.position, target.yaw_rad, now))
