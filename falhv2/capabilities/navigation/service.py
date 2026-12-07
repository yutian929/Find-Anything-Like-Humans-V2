"""Navigation uses L2 RPC and the snapshot map, never a concrete robot type."""

from __future__ import annotations

import math
import time
from typing import Any


def get_robot_pose(client: Any, config: dict) -> dict:
    if client is None:
        if not config.get("nav_action") and not config.get("use_legacy_ros2"):
            raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
        from falhv2.robot_adapter.ros2 import Ros2Navigator
        client = Ros2Navigator(config)
    return client.get_pose()


def navigate_to(db: Any, client: Any, config: dict, *, station_index: int | None = None,
                yaw_index: int | None = None, x: float | None = None, y: float | None = None,
                yaw_deg: float | None = None, timeout_s: float | None = None,
                wait_for_snapshot: bool = True, dry_run: bool = False) -> dict:
    timeout = float(config.get("default_timeout_s", 90.0) if timeout_s is None else timeout_s)
    settle = float(config.get("settle_s", 1.5))
    wait_seconds = float(config.get("wait_snapshot_timeout_s", 4.0))
    target_anchor = None
    previous_capture = None
    if station_index is not None or yaw_index is not None:
        if station_index is None or yaw_index is None:
            raise ValueError("Provide both station_index and yaw_index")
        if getattr(db, "split", False):
            live_grid = client.get_occupancy_grid() if client is not None else {}
            db.validate_active_plan(live_map_id=live_grid.get("map_id"),
                                    live_grid_sha256=live_grid.get("content_sha256"))
        match = next((view for view in db.list_anchor_views()
                      if (view["station_index"], view["yaw_index"]) ==
                      (int(station_index), int(yaw_index))), None)
        if match is None:
            raise ValueError(f"Anchor view ({station_index}, {yaw_index}) not found")
        target_x, target_y = map(float, match["position"])
        yaw_rad = float(match["yaw_rad"])
        target_anchor = {"station_index": int(station_index), "yaw_index": int(yaw_index)}
        previous_capture = match["last_captured_ns"]
    else:
        if x is None or y is None:
            raise ValueError("Provide either an anchor or explicit x and y")
        target_x, target_y = float(x), float(y)
        yaw_rad = math.radians(float(0 if yaw_deg is None else yaw_deg))
    if client is None:
        if not config.get("nav_action") and not config.get("use_legacy_ros2"):
            raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
        from falhv2.robot_adapter.ros2 import Ros2Navigator
        client = Ros2Navigator(config)
    result = client.navigate_to_pose(target_x, target_y, yaw_rad,
                                     timeout_s=timeout, settle_s=settle, dry_run=dry_run)
    result["target_anchor"] = target_anchor
    if target_anchor and not dry_run and result.get("status") == "succeeded" and wait_for_snapshot:
        deadline = time.monotonic() + wait_seconds
        refreshed = False
        while time.monotonic() < deadline:
            current = next((view for view in db.list_anchor_views()
                            if (view["station_index"], view["yaw_index"]) ==
                            (target_anchor["station_index"], target_anchor["yaw_index"])), None)
            if current and current["status"] == "fresh" and current["last_captured_ns"] != previous_capture:
                refreshed = True
                break
            time.sleep(0.2)
        result["snapshot_refreshed"] = refreshed
    return result
