"""Local single-target observation viewpoint selection without mutating global anchor plans."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from falhv2.capabilities.anchor_planning.observation_model import BoxObserver, PointCamera
from falhv2.config import anchor_observation_quality
from .grid_routing import build_safe_grid, dijkstra_from_cell, nearest_safe_cell


def _boxes_to_scene_objects(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scene_objects = []
    for box in boxes:
        corners = box["corners_map"]
        lower = [min(float(pt[axis]) for pt in corners) for axis in range(3)]
        upper = [max(float(pt[axis]) for pt in corners) for axis in range(3)]
        scene_objects.append({
            "id": f"global-{box['id']}",
            "numeric_id": int(box["id"]),
            "position": [(lower[axis] + upper[axis]) / 2.0 for axis in range(3)],
            "aabb": {"min": lower, "max": upper},
        })
    return scene_objects


def select_viewpoint(
    objects_store: Any,
    snapshots_store: Any,
    client: Any,
    system_config: Any,
    *,
    object_id: int | None = None,
    target_xyz: Sequence[float] | None = None,
    box_size_m: float = 0.25,
    top_k: int = 3,
) -> dict[str, Any]:
    """Select reachable, unoccluded observation poses for a target 3D object or coordinate."""
    if client is None:
        raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
    if (object_id is None) == (target_xyz is None):
        raise ValueError("Provide exactly one of object_id or target_xyz")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    obj_map = objects_store.read_boxes() if objects_store is not None else {"revision": 0, "boxes": []}
    scene_objects = _boxes_to_scene_objects(obj_map["boxes"])
    target_index: int | None = None
    target_info: dict[str, Any]

    if object_id is not None:
        oid = int(object_id)
        for idx, obj in enumerate(scene_objects):
            if obj["numeric_id"] == oid:
                target_index = idx
                target_info = {
                    "object_id": oid,
                    "center_m": [round(v, 4) for v in obj["position"]],
                    "aabb": obj["aabb"],
                }
                break
        if target_index is None:
            return {
                "status": "object_not_found",
                "object_id": oid,
                "object_revision": obj_map["revision"],
                "candidates": [],
            }
    else:
        xyz = [float(v) for v in target_xyz]  # type: ignore[arg-type]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError("target_xyz must be three finite [x, y, z] coordinates")
        half = max(0.05, float(box_size_m) / 2.0)
        synth = {
            "id": "query-target",
            "numeric_id": -1,
            "position": xyz,
            "aabb": {"min": [v - half for v in xyz], "max": [v + half for v in xyz]},
        }
        scene_objects.append(synth)
        target_index = len(scene_objects) - 1
        target_info = {"object_id": None, "center_m": [round(v, 4) for v in xyz], "aabb": synth["aabb"]}

    pose = client.get_pose()
    rx, ry, ryaw = float(pose["x"]), float(pose["y"]), float(pose["yaw_rad"])
    planner_cfg = system_config.l4.get("plan-anchors", {}) if system_config is not None else {}
    camera_raw = client.get_camera_calibration()
    effective_cam = {
        **camera_raw,
        "observation_quality": {
            **camera_raw.get("observation_quality", {}),
            **anchor_observation_quality(planner_cfg),
        },
    }
    observer_objs = [{"id": o["id"], "position": o["position"], "aabb": o["aabb"]} for o in scene_objects]
    camera = PointCamera(effective_cam)
    observer = BoxObserver(camera, observer_objs)

    tx, ty, _tz = target_info["center_m"]
    grid_dict = None
    robot_spec = None
    try:
        grid_dict = client.get_occupancy_grid()
        robot_spec = client.get_robot_spec()
    except Exception:
        pass

    built = build_safe_grid(grid_dict, robot_spec)
    dist_map = None
    grid_map = None
    safe = None
    if built is not None:
        grid_map, robot, safe, _ = built
        snap_r = max(0.65, robot.clearance_m + grid_map.resolution * 2.0)
        start_cell = nearest_safe_cell(grid_map, safe, rx, ry, max_snap_m=snap_r)
        if start_cell is not None:
            dist_map, _ = dijkstra_from_cell(grid_map, safe, start_cell)

    trial_positions: list[tuple[float, float]] = []
    trial_yaws: list[float] = []
    trial_meta: list[dict[str, Any]] = []

    # 1) Current pose (no motion) and in-place yaw rotations
    trial_positions.append((rx, ry))
    trial_yaws.append(ryaw)
    trial_meta.append({"motion": "none", "travel_m": 0.0, "station_index": None, "yaw_index": None})

    bearing_cur = math.atan2(ty - ry, tx - rx)
    for offset_deg in (0.0, -12.0, 12.0, -25.0, 25.0):
        cand_yaw = math.remainder(bearing_cur + math.radians(offset_deg), 2.0 * math.pi)
        trial_positions.append((rx, ry))
        trial_yaws.append(cand_yaw)
        trial_meta.append({"motion": "rotate_in_place", "travel_m": 0.0, "station_index": None, "yaw_index": None})

    # 2) Existing planned anchor views
    views = snapshots_store.list_anchor_views() if snapshots_store is not None else []
    for v in views:
        vx, vy = float(v["position"][0]), float(v["position"][1])
        travel = math.hypot(vx - rx, vy - ry)
        if grid_map is not None and safe is not None and dist_map is not None:
            vc = nearest_safe_cell(grid_map, safe, vx, vy, max_snap_m=0.5)
            if vc is None or not np.isfinite(dist_map[vc]):
                continue
            travel = float(dist_map[vc])
        trial_positions.append((vx, vy))
        trial_yaws.append(float(v["yaw_rad"]))
        trial_meta.append({
            "motion": "anchor",
            "travel_m": travel,
            "station_index": int(v["station_index"]),
            "yaw_index": int(v["yaw_index"]),
            "anchor_status": v["status"],
        })

    # 3) Local reachable safe grid cells around target
    if grid_map is not None and safe is not None and dist_map is not None:
        rows, cols = np.nonzero(safe & np.isfinite(dist_map))
        wx = grid_map.origin[0] + (cols + 0.5) * grid_map.resolution
        wy = grid_map.origin[1] + (grid_map.height - rows - 0.5) * grid_map.resolution
        horiz = np.hypot(wx - tx, wy - ty)
        in_ring = (horiz >= max(0.15, camera.min_distance - 0.35)) & (horiz <= camera.max_distance + 0.35)
        ring_indices = np.flatnonzero(in_ring)
        # Stratify across 8 azimuth sectors around target so occluders on the near side never starve side/back views
        if len(ring_indices) > 240:
            angles = np.arctan2(wy[ring_indices] - ty, wx[ring_indices] - tx)
            sectors = np.floor((angles + math.pi) / (2.0 * math.pi) * 8.0).astype(int) % 8
            kept: list[np.ndarray] = []
            for sec in range(8):
                sec_mask = ring_indices[sectors == sec]
                if len(sec_mask):
                    sec_order = np.argsort(dist_map[rows[sec_mask], cols[sec_mask]])[:30]
                    kept.append(sec_mask[sec_order])
            ring_indices = np.concatenate(kept) if kept else ring_indices[:240]
        for idx in ring_indices:
            cx, cy = float(wx[idx]), float(wy[idx])
            travel = float(dist_map[rows[idx], cols[idx]])
            base_bearing = math.atan2(ty - cy, tx - cx)
            for off_deg in (0.0, -15.0, 15.0):
                cyaw = math.remainder(base_bearing + math.radians(off_deg), 2.0 * math.pi)
                trial_positions.append((cx, cy))
                trial_yaws.append(cyaw)
                trial_meta.append({"motion": "local_pose", "travel_m": travel, "station_index": None, "yaw_index": None})

    records = observer.evaluate(target_index, np.asarray(trial_positions), np.asarray(trial_yaws))
    scored_qualified: list[tuple[tuple[int, float], dict[str, Any]]] = []
    scored_partial: list[tuple[float, dict[str, Any]]] = []

    for (px, py), pyaw, meta, rec in zip(trial_positions, trial_yaws, trial_meta, records):
        dyaw_rad = abs(math.remainder(pyaw - ryaw, 2.0 * math.pi))
        entry = {
            "motion": meta["motion"],
            "x": round(float(px), 4),
            "y": round(float(py), 4),
            "yaw_rad": round(float(pyaw), 4),
            "yaw_deg": round(math.degrees(float(pyaw)), 2),
            "station_index": meta["station_index"],
            "yaw_index": meta["yaw_index"],
            "travel_distance_m": round(float(meta["travel_m"]), 4),
            "turn_deg": round(math.degrees(dyaw_rad), 2),
            "qualified": bool(rec["qualified"]),
            "reason": rec["reason"],
            "in_frame_fraction": round(float(rec["in_frame_fraction"] or 0.0), 4),
            "visible_fraction": round(float(rec["visible_fraction"] or 0.0), 4),
            "visible_pixels": round(float(rec["visible_pixels"] or 0.0), 1),
            "observation_score": round(float(rec["observation_score"] or 0.0), 4),
            "occluder_ids": rec.get("occluder_ids") or [],
        }
        if meta.get("anchor_status") is not None:
            entry["anchor_status"] = meta["anchor_status"]
        tier = 0 if meta["motion"] == "none" else (1 if meta["motion"] == "rotate_in_place" else 2)
        cost = float(meta["travel_m"]) + 0.25 * dyaw_rad - 0.4 * float(rec["observation_score"] or 0.0)
        if rec["qualified"]:
            scored_qualified.append(((tier, cost), entry))
        elif (rec["visible_fraction"] or 0.0) >= 0.25 and (rec["in_frame_fraction"] or 0.0) >= 0.4:
            scored_partial.append((cost - float(rec["visible_fraction"] or 0.0), entry))

    scored_qualified.sort(key=lambda pair: pair[0])
    scored_partial.sort(key=lambda pair: pair[0])

    # Deduplicate near-identical poses
    chosen: list[dict[str, Any]] = []
    for _, cand in [*scored_qualified, *scored_partial]:
        if any(
            math.hypot(cand["x"] - prev["x"], cand["y"] - prev["y"]) < 0.08
            and abs(math.remainder(cand["yaw_rad"] - prev["yaw_rad"], 2.0 * math.pi)) < math.radians(8.0)
            for prev in chosen
        ):
            continue
        chosen.append(cand)
        if len(chosen) >= int(top_k):
            break

    has_qualified = any(c["qualified"] for c in chosen)
    return {
        "status": "ok" if has_qualified else ("partial_viewpoint" if chosen else "no_viewpoint"),
        "object_revision": obj_map["revision"],
        "target": target_info,
        "recommended": chosen[0] if chosen else None,
        "candidates": chosen,
    }
