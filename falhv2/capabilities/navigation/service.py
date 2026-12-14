"""Navigation uses L2 RPC and the snapshot map, never a concrete robot type."""

from __future__ import annotations

import math
import time
from typing import Any

from .grid_routing import check_step_clearance
from .viewpoint import select_viewpoint


STEP_ACTIONS = frozenset({"turn_left", "turn_right", "forward", "backward", "step_left", "step_right"})


def get_robot_pose(client: Any, config: dict) -> dict:
    if client is None:
        raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
    return client.get_pose()


def navigate_to(
    db: Any,
    client: Any,
    config: dict,
    *,
    station_index: int | None = None,
    yaw_index: int | None = None,
    x: float | None = None,
    y: float | None = None,
    yaw_deg: float | None = None,
    object_id: int | None = None,
    objects_store: Any = None,
    system_config: Any = None,
    timeout_s: float | None = None,
    wait_for_snapshot: bool = True,
    dry_run: bool = False,
) -> dict:
    timeout = float(config.get("default_timeout_s", 90.0) if timeout_s is None else timeout_s)
    settle = float(config.get("settle_s", 1.5))
    wait_seconds = float(config.get("wait_snapshot_timeout_s", 4.0))
    target_anchor = None
    previous_capture = None
    selected_viewpoint = None

    if object_id is not None:
        if any(v is not None for v in (station_index, yaw_index, x, y)):
            raise ValueError("object_id cannot be combined with station_index/yaw_index or explicit x/y")
        vp = select_viewpoint(
            objects_store, db, client, system_config, object_id=int(object_id), top_k=3
        )
        rec = vp.get("recommended")
        if rec is None:
            return {"status": vp["status"], "object_id": int(object_id), "viewpoint_plan": vp}
        selected_viewpoint = rec
        if rec["motion"] == "none":
            return {
                "status": "succeeded",
                "motion": "none",
                "dry_run": dry_run,
                "x": rec["x"],
                "y": rec["y"],
                "yaw_rad": rec["yaw_rad"],
                "object_id": int(object_id),
                "selected_viewpoint": rec,
            }
        if rec.get("station_index") is not None and rec.get("yaw_index") is not None:
            station_index = int(rec["station_index"])
            yaw_index = int(rec["yaw_index"])
        else:
            x, y, yaw_deg = float(rec["x"]), float(rec["y"]), float(rec["yaw_deg"])

    if station_index is not None or yaw_index is not None:
        if station_index is None or yaw_index is None:
            raise ValueError("Provide both station_index and yaw_index")
        if getattr(db, "split", False):
            live_grid = client.get_occupancy_grid() if client is not None else {}
            db.validate_active_plan(
                live_map_id=live_grid.get("map_id"),
                live_grid_sha256=live_grid.get("content_sha256"),
            )
        match = next(
            (
                view
                for view in db.list_anchor_views()
                if (view["station_index"], view["yaw_index"]) == (int(station_index), int(yaw_index))
            ),
            None,
        )
        if match is None:
            raise ValueError(f"Anchor view ({station_index}, {yaw_index}) not found")
        target_x, target_y = map(float, match["position"])
        yaw_rad = float(match["yaw_rad"])
        target_anchor = {"station_index": int(station_index), "yaw_index": int(yaw_index)}
        previous_capture = match["last_captured_ns"]
    else:
        if x is None or y is None:
            raise ValueError("Provide an anchor, object_id, or explicit x and y")
        target_x, target_y = float(x), float(y)
        yaw_rad = math.radians(float(0 if yaw_deg is None else yaw_deg))

    if client is None:
        raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
    result = client.navigate_to_pose(
        target_x, target_y, yaw_rad, timeout_s=timeout, settle_s=settle, dry_run=dry_run
    )
    result["target_anchor"] = target_anchor
    if selected_viewpoint is not None:
        result["selected_viewpoint"] = selected_viewpoint
    if target_anchor and not dry_run and result.get("status") == "succeeded" and wait_for_snapshot:
        deadline = time.monotonic() + wait_seconds
        refreshed = False
        while time.monotonic() < deadline:
            current = next(
                (
                    view
                    for view in db.list_anchor_views()
                    if (view["station_index"], view["yaw_index"])
                    == (target_anchor["station_index"], target_anchor["yaw_index"])
                ),
                None,
            )
            if current and current["status"] == "fresh" and current["last_captured_ns"] != previous_capture:
                refreshed = True
                break
            time.sleep(0.2)
        result["snapshot_refreshed"] = refreshed
    return result


def move_step(
    client: Any,
    config: dict,
    *,
    action: str,
    amount: float | None = None,
    timeout_s: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Perform a small, collision-checked active-observation step or yaw adjustment."""
    if client is None:
        raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
    if action not in STEP_ACTIONS:
        raise ValueError(f"action must be one of {sorted(STEP_ACTIONS)}")

    is_turn = action in ("turn_left", "turn_right")
    mag = float((25.0 if is_turn else 0.30) if amount is None else amount)
    if not math.isfinite(mag) or mag <= 0:
        raise ValueError("amount must be a positive finite number")
    if is_turn and mag > 180.0:
        raise ValueError("turn amount in degrees must be <= 180")
    if not is_turn and mag > 0.80:
        raise ValueError("step translation amount in meters must be <= 0.80")

    fwd, lat, dyaw_rad = 0.0, 0.0, 0.0
    if action == "turn_left":
        dyaw_rad = math.radians(mag)
    elif action == "turn_right":
        dyaw_rad = -math.radians(mag)
    elif action == "forward":
        fwd = mag
    elif action == "backward":
        fwd = -mag
    elif action == "step_left":
        lat = mag
    elif action == "step_right":
        lat = -mag

    pose = client.get_pose()
    sx, sy, syaw = float(pose["x"]), float(pose["y"]), float(pose["yaw_rad"])
    tx = sx + math.cos(syaw) * fwd - math.sin(syaw) * lat
    ty = sy + math.sin(syaw) * fwd + math.cos(syaw) * lat

    clearance_info: dict[str, Any] = {"checked": False, "safe": True}
    if not is_turn:
        try:
            grid_dict = client.get_occupancy_grid()
            robot_spec = client.get_robot_spec()
            clearance_info = check_step_clearance(grid_dict, robot_spec, sx, sy, tx, ty)
        except Exception:
            clearance_info = {"checked": False, "safe": True, "reason": "grid_unavailable"}
        if not clearance_info["safe"]:
            return {
                "status": "blocked_by_obstacle",
                "action": action,
                "amount": mag,
                "start_pose": {"x": sx, "y": sy, "yaw_rad": syaw},
                "attempted_target": {"x": tx, "y": ty},
                "clearance": clearance_info,
            }

    step_timeout = float(config.get("step_timeout_s", 25.0) if timeout_s is None else timeout_s)
    settle = min(1.0, float(config.get("settle_s", 1.0)))
    res = client.move_relative(
        forward_m=fwd,
        lateral_m=lat,
        dyaw_rad=dyaw_rad,
        timeout_s=step_timeout,
        settle_s=settle,
        dry_run=dry_run,
    )
    return {
        **res,
        "action": action,
        "amount": mag,
        "clearance": clearance_info,
    }
