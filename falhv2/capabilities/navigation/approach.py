"""Plan a reachable stop in front of a measured point. Navigation stays in L4."""

from __future__ import annotations

import math
import numpy as np

from .grid_routing import build_safe_grid, dijkstra_from_cell, nearest_safe_cell


def _reachability(client, x, y):
    # Some adapters provide an exact path query. Otherwise use the same inflated
    # grid as L4 waypoint planning. Do not send an unchecked goal if it is missing.
    exact = getattr(client, "can_reach", None)
    if callable(exact):
        return exact
    built = build_safe_grid(client.get_occupancy_grid(), client.get_robot_spec())
    if built is None:
        return None
    grid, _, safe, _ = built
    start = nearest_safe_cell(grid, safe, x, y, max_snap_m=0)
    if start is None:
        return None
    distances, _ = dijkstra_from_cell(grid, safe, start)

    def reachable(tx, ty):
        cell = nearest_safe_cell(grid, safe, tx, ty, max_snap_m=0)
        return cell is not None and math.isfinite(distances[cell])

    return reachable


def plan_approach(client, xyz, *, stand_off_m, tolerance_m, increment_m, min_move_m):
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        raise ValueError("Expected a finite XYZ target")
    if not all(
        math.isfinite(v) and v > 0 for v in (stand_off_m, tolerance_m, increment_m, min_move_m)
    ):
        raise ValueError("Expected positive finite approach distances")
    pose = client.get_pose()
    x, y = float(pose["x"]), float(pose["y"])
    dx, dy = xyz[0] - x, xyz[1] - y
    distance = math.hypot(dx, dy)
    if not math.isfinite(distance):
        raise ValueError("Invalid approach pose")
    if distance <= stand_off_m + tolerance_m:
        return {"status": "within_range"}
    reachable = _reachability(client, x, y)
    if reachable is not None:
        for offset in np.arange(stand_off_m, distance - min_move_m, increment_m):
            scale = 1 - float(offset) / distance
            tx, ty = x + dx * scale, y + dy * scale
            if reachable(tx, ty):
                return {
                    "status": "planned",
                    "target": {"x": tx, "y": ty, "yaw_deg": math.degrees(math.atan2(dy, dx))},
                }
    return {"status": "no_approach"}
