"""2D safe-grid reachability, shortest-path routing, and step clearance checks."""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np

from falhv2.capabilities.anchor_planning.regions_extractor import (
    Cell,
    GridMap,
    PlanningError,
    Robot,
    distance_field,
)
from falhv2.robot_adapter.models import GridData


DEFAULT_ROBOT_SPEC = {
    "robot": {
        "footprint_width_m": 0.512,
        "footprint_length_m": 0.650,
        "safety_margin_m": 0.08,
    }
}


def build_safe_grid(
    grid_dict: dict[str, Any] | None,
    robot_spec: dict[str, Any] | None = None,
) -> tuple[GridMap, Robot, np.ndarray, np.ndarray] | None:
    """Return (grid_map, robot, safe_mask, clearance_grid_m) or None if grid is unavailable."""
    if not grid_dict or "rows" not in grid_dict:
        return None
    try:
        gdata = GridData(**{k: grid_dict[k] for k in GridData.__dataclass_fields__ if k in grid_dict})
        grid_map = GridMap.from_scene({"grid": gdata.to_scene_grid()})
    except Exception:
        try:
            grid_map = GridMap(
                rows=tuple(grid_dict["rows"]),
                resolution=float(grid_dict["resolution"]),
                origin=(float(grid_dict["origin"][0]), float(grid_dict["origin"][1])),
            )
        except Exception:
            return None
    spec = robot_spec if (robot_spec and "robot" in robot_spec) else DEFAULT_ROBOT_SPEC
    robot = Robot.from_config(spec)
    blocked, clearance = distance_field(grid_map, full=False)
    safe = (~blocked) & (clearance + 1e-10 >= robot.clearance_m)
    return grid_map, robot, safe, clearance


def nearest_safe_cell(
    grid_map: GridMap,
    safe: np.ndarray,
    x: float,
    y: float,
    *,
    max_snap_m: float = 0.65,
) -> Cell | None:
    """Locate the safe cell containing (x, y), or snap to the closest safe cell within max_snap_m."""
    try:
        row, col = grid_map.world_to_cell(x, y)
        if safe[row, col]:
            return (row, col)
    except PlanningError:
        pass
    rows, cols = np.nonzero(safe)
    if len(rows) == 0:
        return None
    wx = grid_map.origin[0] + (cols + 0.5) * grid_map.resolution
    wy = grid_map.origin[1] + (grid_map.height - rows - 0.5) * grid_map.resolution
    dists = np.hypot(wx - float(x), wy - float(y))
    best = int(np.argmin(dists))
    if float(dists[best]) > max_snap_m:
        return None
    return (int(rows[best]), int(cols[best]))


def dijkstra_from_cell(
    grid_map: GridMap,
    safe: np.ndarray,
    start: Cell,
) -> tuple[np.ndarray, dict[Cell, Cell]]:
    """8-connected shortest path tree over safe cells without cutting obstacle corners."""
    h, w = safe.shape
    dist = np.full((h, w), np.inf, dtype=np.float64)
    parents: dict[Cell, Cell] = {}
    if not (0 <= start[0] < h and 0 <= start[1] < w and safe[start]):
        return dist, parents
    dist[start] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, start[0], start[1])]
    res = grid_map.resolution
    diag = res * math.sqrt(2.0)
    neighbors = (
        (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
        (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
    )
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c] + 1e-12:
            continue
        for dr, dc, step_cost in neighbors:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w and safe[nr, nc]):
                continue
            if dr != 0 and dc != 0 and not (safe[r + dr, c] and safe[r, c + dc]):
                continue
            nd = d + step_cost
            if nd + 1e-12 < dist[nr, nc]:
                dist[nr, nc] = nd
                parents[(nr, nc)] = (r, c)
                heapq.heappush(pq, (nd, nr, nc))
    return dist, parents


def reconstruct_world_path(
    grid_map: GridMap,
    parents: dict[Cell, Cell],
    start: Cell,
    goal: Cell,
) -> list[tuple[float, float]]:
    if goal == start:
        return [grid_map.cell_to_world(start)]
    if goal not in parents:
        return []
    cells = [goal]
    cur = goal
    while cur != start:
        cur = parents[cur]
        cells.append(cur)
    cells.reverse()
    return [grid_map.cell_to_world(c) for c in cells]


def check_step_clearance(
    grid_dict: dict[str, Any] | None,
    robot_spec: dict[str, Any] | None,
    sx: float,
    sy: float,
    tx: float,
    ty: float,
) -> dict[str, Any]:
    """Verify that a short linear step stays inside free cells with adequate robot clearance."""
    built = build_safe_grid(grid_dict, robot_spec)
    if built is None:
        return {"checked": False, "safe": True, "reason": "grid_unavailable"}
    grid_map, robot, _safe, _clearance = built
    dist = math.hypot(tx - sx, ty - sy)
    if dist <= 1e-6:
        return {"checked": True, "safe": True, "min_clearance_m": float(grid_map.clearance_at(sx, sy))}
    samples = max(2, int(math.ceil(dist / max(0.02, grid_map.resolution * 0.5))) + 1)
    min_clear = float("inf")
    for idx in range(1, samples):
        alpha = idx / (samples - 1)
        px = sx + alpha * (tx - sx)
        py = sy + alpha * (ty - sy)
        try:
            r, c = grid_map.world_to_cell(px, py)
        except PlanningError:
            return {"checked": True, "safe": False, "reason": "out_of_map_bounds", "min_clearance_m": 0.0}
        if grid_map.rows[r][c] != ".":
            return {"checked": True, "safe": False, "reason": "occupied_or_unknown_cell", "min_clearance_m": 0.0}
        min_clear = min(min_clear, float(grid_map.clearance_at(px, py)))
    required = robot.clearance_m
    if min_clear + 1e-6 < required:
        return {
            "checked": True,
            "safe": False,
            "reason": "insufficient_obstacle_clearance",
            "min_clearance_m": round(min_clear, 4),
            "required_clearance_m": round(required, 4),
        }
    return {
        "checked": True,
        "safe": True,
        "min_clearance_m": round(min_clear, 4),
        "required_clearance_m": round(required, 4),
    }
