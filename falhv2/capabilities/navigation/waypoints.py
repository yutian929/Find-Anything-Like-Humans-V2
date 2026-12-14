"""Plan low-detour en-route anchor stops to opportunistically refresh snapshots."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .grid_routing import build_safe_grid, dijkstra_from_cell, nearest_safe_cell, reconstruct_world_path


def _point_to_polyline_progress(
    px: float, py: float, path: list[tuple[float, float]]
) -> tuple[float, float]:
    """Return (min_distance_m, arc_progress_m) from point (px, py) to a 2D polyline."""
    if not path:
        return float("inf"), 0.0
    if len(path) == 1:
        return math.hypot(px - path[0][0], py - path[0][1]), 0.0
    best_dist = float("inf")
    best_prog = 0.0
    cum = 0.0
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        dx, dy = x1 - x0, y1 - y0
        seg_len_sq = dx * dx + dy * dy
        seg_len = math.sqrt(seg_len_sq)
        if seg_len_sq <= 1e-12:
            t = 0.0
        else:
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / seg_len_sq))
        cx, cy = x0 + t * dx, y0 + t * dy
        d = math.hypot(px - cx, py - cy)
        if d < best_dist:
            best_dist = d
            best_prog = cum + t * seg_len
        cum += seg_len
    return best_dist, best_prog


def plan_waypoints(
    db: Any,
    client: Any,
    config: dict[str, Any],
    *,
    station_index: int | None = None,
    yaw_index: int | None = None,
    x: float | None = None,
    y: float | None = None,
    yaw_deg: float | None = None,
    corridor_radius_m: float = 0.8,
    max_waypoints: int = 3,
    max_detour_ratio: float = 0.35,
    include_fresh_older_than_s: float | None = None,
) -> dict[str, Any]:
    """Plan an ordered route to a primary target while inserting low-detour anchor refreshes."""
    if client is None:
        raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
    if corridor_radius_m < 0 or max_waypoints < 0 or max_detour_ratio < 0:
        raise ValueError("corridor_radius_m, max_waypoints, and max_detour_ratio must be nonnegative")

    views = db.list_anchor_views() if db is not None else []
    target_anchor: tuple[int, int] | None = None
    if station_index is not None or yaw_index is not None:
        if station_index is None or yaw_index is None:
            raise ValueError("Provide both station_index and yaw_index")
        match = next(
            (v for v in views if (v["station_index"], v["yaw_index"]) == (int(station_index), int(yaw_index))),
            None,
        )
        if match is None:
            raise ValueError(f"Anchor view ({station_index}, {yaw_index}) not found")
        tx, ty = float(match["position"][0]), float(match["position"][1])
        tyaw_deg = float(match.get("yaw_deg", round(math.degrees(float(match["yaw_rad"])), 2)))
        target_anchor = (int(station_index), int(yaw_index))
        target_status = match["status"]
    else:
        if x is None or y is None:
            raise ValueError("Provide either target anchor (station_index, yaw_index) or explicit (x, y)")
        tx, ty = float(x), float(y)
        tyaw_deg = float(0.0 if yaw_deg is None else yaw_deg)
        target_status = None

    pose = client.get_pose()
    sx, sy = float(pose["x"]), float(pose["y"])

    grid_dict = None
    robot_spec = None
    try:
        grid_dict = client.get_occupancy_grid()
        robot_spec = client.get_robot_spec()
    except Exception:
        pass

    built = build_safe_grid(grid_dict, robot_spec)
    dist_from_start = None
    grid_map = None
    safe = None
    if built is not None:
        grid_map, robot, safe, _ = built
        snap_r = max(0.65, robot.clearance_m + grid_map.resolution * 2.0)
        start_cell = nearest_safe_cell(grid_map, safe, sx, sy, max_snap_m=snap_r)
        goal_cell = nearest_safe_cell(grid_map, safe, tx, ty, max_snap_m=snap_r)
        if start_cell is None or goal_cell is None:
            return {
                "status": "unreachable",
                "error": "Start or target pose lies outside traversable safe grid",
                "start_pose": pose,
            }
        dist_from_start, parents = dijkstra_from_cell(grid_map, safe, start_cell)
        if not np.isfinite(dist_from_start[goal_cell]):
            return {
                "status": "unreachable",
                "error": "No obstacle-free path connects current robot pose to target",
                "start_pose": pose,
            }
        path = reconstruct_world_path(grid_map, parents, start_cell, goal_cell)
        direct_dist = float(dist_from_start[goal_cell])
    else:
        path = [(sx, sy), (tx, ty)]
        direct_dist = math.hypot(tx - sx, ty - sy)

    now_ns = time.time_ns()
    candidates: list[dict[str, Any]] = []
    for v in views:
        key = (int(v["station_index"]), int(v["yaw_index"]))
        if target_anchor is not None and key == target_anchor:
            continue
        v_status = str(v["status"])
        eligible = v_status in ("unvisited", "stale")
        if not eligible and include_fresh_older_than_s is not None and v_status == "fresh":
            cap_ns = v.get("last_captured_ns")
            if cap_ns is None or (now_ns - int(cap_ns)) / 1e9 >= float(include_fresh_older_than_s):
                eligible = True
        if not eligible:
            continue
        vx, vy = float(v["position"][0]), float(v["position"][1])
        if grid_map is not None and safe is not None and dist_from_start is not None:
            v_cell = nearest_safe_cell(grid_map, safe, vx, vy, max_snap_m=0.5)
            if v_cell is None or not np.isfinite(dist_from_start[v_cell]):
                continue
        corridor_d, progress = _point_to_polyline_progress(vx, vy, path)
        if corridor_d > corridor_radius_m + 1e-9:
            continue
        priority = 0 if v_status == "unvisited" else (1 if v_status == "stale" else 2)
        candidates.append({
            "station_index": key[0],
            "yaw_index": key[1],
            "position": [vx, vy],
            "yaw_deg": float(v.get("yaw_deg", round(math.degrees(float(v["yaw_rad"])), 2))),
            "view_status": v_status,
            "corridor_distance_m": round(corridor_d, 4),
            "path_progress_m": progress,
            "priority": priority,
        })

    # Rank by status priority and closeness to the corridor, then insert in monotonic path order.
    candidates.sort(key=lambda c: (c["priority"], c["corridor_distance_m"], c["path_progress_m"]))

    def _leg_dist(ax: float, ay: float, bx: float, by: float) -> float:
        if grid_map is not None and safe is not None:
            ca = nearest_safe_cell(grid_map, safe, ax, ay, max_snap_m=0.65)
            cb = nearest_safe_cell(grid_map, safe, bx, by, max_snap_m=0.65)
            if ca is not None and cb is not None:
                dmap, _ = dijkstra_from_cell(grid_map, safe, ca)
                if np.isfinite(dmap[cb]):
                    return float(dmap[cb])
        return math.hypot(bx - ax, by - ay)

    def _route_length(stops: list[dict[str, Any]]) -> float:
        pts = [(sx, sy)] + [(float(s["position"][0]), float(s["position"][1])) for s in stops] + [(tx, ty)]
        total = 0.0
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            if math.hypot(bx - ax, by - ay) <= 1e-6:
                continue
            total += _leg_dist(ax, ay, bx, by)
        return total

    max_allowed_dist = direct_dist * (1.0 + float(max_detour_ratio)) + 0.5
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if len(selected) >= int(max_waypoints):
            break
        trial = sorted([*selected, cand], key=lambda item: (item["path_progress_m"], item["station_index"], item["yaw_index"]))
        if _route_length(trial) <= max_allowed_dist + 1e-9:
            selected = trial

    planned_dist = _route_length(selected)
    enroute = [
        {
            "role": "enroute_refresh",
            "station_index": c["station_index"],
            "yaw_index": c["yaw_index"],
            "position": c["position"],
            "yaw_deg": c["yaw_deg"],
            "view_status": c["view_status"],
            "corridor_distance_m": c["corridor_distance_m"],
        }
        for c in selected
    ]
    primary = {
        "role": "primary_target",
        "station_index": target_anchor[0] if target_anchor else None,
        "yaw_index": target_anchor[1] if target_anchor else None,
        "position": [tx, ty],
        "yaw_deg": tyaw_deg,
        "view_status": target_status,
    }
    return {
        "status": "ok",
        "start_pose": {"x": sx, "y": sy, "yaw_rad": float(pose["yaw_rad"])},
        "direct_distance_m": round(direct_dist, 4),
        "planned_distance_m": round(planned_dist, 4),
        "detour_distance_m": round(max(0.0, planned_dist - direct_dist), 4),
        "enroute_waypoints": enroute,
        "target": primary,
        "route": [*enroute, primary],
    }
