"""Deterministic closed-loop search workflow built strictly on top of SearchAgentToolkit.

Demonstrates how an LLM agent (or direct CLI user) chains the 4 core capabilities:
1. Check existing snapshots with `valen_search(query)`
2. If no anchor plan exists yet and `auto_plan=True`, call `plan_anchors()`
3. Optionally iterate over `unvisited` / `stale` views (`navigate_to` -> incremental `valen_search`)
"""
from __future__ import annotations

import math
from typing import Any

from .registry import SearchAgentToolkit


def run_active_find(
    toolkit: SearchAgentToolkit,
    query: str,
    *,
    allow_navigation: bool = False,
    auto_plan: bool = True,
    max_visits: int = 10,
    dry_run_nav: bool = False,
    predicate_min: float | None = None,
    bbox_min: float | None = None,
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    status_info = toolkit.get_world_status()
    steps.append({"step": "get_world_status", "summary": status_info["anchor_views"]})

    # 1. Search existing snapshots first
    first_pass = toolkit.valen_search(query, predicate_min=predicate_min, bbox_min=bbox_min)
    steps.append(
        {
            "step": "initial_valen_search",
            "status": first_pass["status"],
            "evaluated_latest_views": first_pass["evaluated_latest_views"],
        }
    )
    if first_pass["status"] in ("found_latest", "found_historical"):
        return {"status": first_pass["status"], "query": query, "result": first_pass, "steps": steps}

    # 2. Plan anchors if none exist yet
    if status_info["plan_revision"] == 0 and auto_plan and status_info["has_grid"]:
        plan_res = toolkit.plan_anchors()
        steps.append(
            {
                "step": "plan_anchors",
                "plan_revision": plan_res["plan_revision"],
                "anchor_count": plan_res["anchor_count"],
                "photo_count": plan_res["photo_count"],
            }
        )

    if not allow_navigation:
        pending = toolkit.list_anchors()["views"]
        todo = [[v["station_index"], v["yaw_index"], v["status"]] for v in pending if v["status"] in ("unvisited", "stale")]
        return {
            "status": first_pass["status"],
            "query": query,
            "navigation_enabled": False,
            "pending_anchors": todo,
            "result": first_pass,
            "steps": steps,
        }

    # 3. Order unvisited / stale anchors by proximity to current robot pose
    all_views = toolkit.list_anchor_views_sorted_for_patrol() if hasattr(toolkit, "list_anchor_views_sorted_for_patrol") else toolkit.list_anchors()["views"]
    candidates = [v for v in all_views if v["status"] in ("unvisited", "stale")]
    try:
        cur_pose = toolkit.get_robot_pose()
        rx, ry = float(cur_pose["x"]), float(cur_pose["y"])
        candidates.sort(key=lambda v: (0 if v["status"] == "unvisited" else 1, math.hypot(v["position"][0] - rx, v["position"][1] - ry)))
    except Exception:
        pass

    visited = 0
    last_search = first_pass
    for view in candidates[: max(0, int(max_visits))]:
        si, yi = int(view["station_index"]), int(view["yaw_index"])
        nav_res = toolkit.navigate_to(
            station_index=si,
            yaw_index=yi,
            wait_for_snapshot=True,
            dry_run=dry_run_nav,
        )
        steps.append({"step": "navigate_to", "anchor": [si, yi], "nav_status": nav_res.get("status"), "snapshot_refreshed": nav_res.get("snapshot_refreshed")})
        visited += 1
        if dry_run_nav or nav_res.get("status") != "succeeded":
            continue

        inc_search = toolkit.valen_search(
            query,
            predicate_min=predicate_min,
            bbox_min=bbox_min,
            only_views=[(si, yi)],
        )
        last_search = inc_search
        steps.append({"step": "incremental_valen_search", "anchor": [si, yi], "status": inc_search["status"]})
        if inc_search["status"] in ("found_latest", "found_historical"):
            return {"status": inc_search["status"], "query": query, "visited_count": visited, "result": inc_search, "steps": steps}

    return {
        "status": last_search["status"],
        "query": query,
        "visited_count": visited,
        "result": last_search,
        "steps": steps,
    }
