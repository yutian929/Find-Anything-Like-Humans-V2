"""Anchor planning across the object and snapshot map stores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from typing import Any

from falhv2.capabilities.anchor_planning.anchor_export import export_plan, export_safe_regions
from falhv2.capabilities.anchor_planning.planning import plan as run_planner
from falhv2.config import anchor_observation_quality
from falhv2.robot_adapter.models import GridData
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore


REPO_ROOT = Path(__file__).resolve().parents[3]
VIEWER_TEMPLATE = Path(__file__).with_name("anchor_selector.html")


def _make_planner_namespace(planner_cfg: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        YAW_STEP_DEG=float(planner_cfg.get("yaw_step_deg", 30.0)),
        OBSERVATION_WORKERS=int(planner_cfg.get("observation_workers", 4)),
        OBSERVATION_EXECUTOR=str(planner_cfg.get("observation_executor", "processes")),
        SELECTION_TIME_LIMIT_S=planner_cfg.get("selection_time_limit_s"),
        AUDIT_SAMPLE_GRID=int(planner_cfg.get("audit_sample_grid", 96)),
        MAX_AUDIT_RETRIES=int(planner_cfg.get("max_audit_retries", 3)),
        SAME_COST_REPAIR_TIME_LIMIT_S=float(planner_cfg.get("same_cost_repair_time_limit_s", 2.0)),
    )


def scene_from_boxes(grid: GridData, object_map: dict[str, Any]) -> dict:
    """Build the same map-frame geometry for frozen and live inputs."""
    if object_map["map_id"] and grid.map_id != object_map["map_id"] and object_map["boxes"]:
        raise ValueError("Object map and occupancy grid have different map IDs")
    scene_objects = []
    for box in object_map["boxes"]:
        corners = box["corners_map"]
        lower = [min(point[axis] for point in corners) for axis in range(3)]
        upper = [max(point[axis] for point in corners) for axis in range(3)]
        scene_objects.append({
            "id": f"global-{box['id']}",
            "position": [(lower[axis] + upper[axis]) / 2 for axis in range(3)],
            "aabb": {"min": lower, "max": upper},
            "obb": {"corners_map": corners},
        })
    return {"name": grid.map_id, "grid": grid.to_scene_grid(), "objects": scene_objects}


def plan_anchors_from_live(
    db_path: str | Path,
    *,
    snapshot_db_path: str | Path | None = None,
    snapshots_dir: str | Path | None = None,
    robot_config: dict[str, Any],
    camera_config: dict[str, Any],
    planner_cfg: dict[str, Any] | None = None,
    robot_client: Any,
    yaw_step_deg: float | None = None,
    station_spacing_m: float = 0.25,
    dry_run: bool = False,
    selection_time_limit_s: float | None = None,
    output_dir: str | Path | None = None,
    export_artifacts: bool = True,
) -> dict[str, Any]:
    """Plan from the current L2 grid and object-map 3D boxes."""
    started = perf_counter()
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be boolean")
    p_cfg = dict(planner_cfg or {})
    # L2 supplies calibration. Older adapters may also send thresholds, but L4 owns these five.
    effective_cam = {
        **camera_config,
        "observation_quality": {
            **camera_config.get("observation_quality", {}),
            **anchor_observation_quality(p_cfg),
        },
    }
    objects = ObjectMapStore(db_path)

    grid = GridData(**robot_client.get_occupancy_grid())
    object_map = objects.read_boxes()
    scene = scene_from_boxes(grid, object_map)
    map_id = grid.map_id
    grid_revision = grid.revision
    object_revision = object_map["revision"]
    grid_sha = grid.content_sha256

    result, regions, stations, candidates = run_planner(
        scene,
        robot_config,
        effective_cam,
        yaw_step_deg=yaw_step_deg,
        station_spacing_m=station_spacing_m,
        selection_time_limit_s=selection_time_limit_s,
        project_config=_make_planner_namespace(p_cfg),
    )
    scene_bytes = json.dumps(scene, sort_keys=True).encode("utf-8")
    result["map_sha256"] = hashlib.sha256(scene_bytes).hexdigest()
    result["grid_sha256"] = grid_sha
    result["source_objects"] = [{"id": obj["id"], "aabb": obj["aabb"]}
                                for obj in scene["objects"]]
    result["camera_sha256"] = hashlib.sha256(json.dumps(effective_cam, sort_keys=True).encode()).hexdigest()
    result["camera_config"] = effective_cam
    result["robot_sha256"] = hashlib.sha256(json.dumps(robot_config, sort_keys=True).encode()).hexdigest()

    pub = {"plan_revision": None, "inherited_views": 0}
    if not dry_run:
        snapshots = SnapshotMapStore(objects, snapshot_db_path or Path(db_path).parent / "snapshot.db", snapshots_dir)
        pub = snapshots.publish_anchor_plan(
            result, grid_revision_used=grid_revision,
            object_revision_used=object_revision, map_id=map_id,
        )
    planned = perf_counter()

    exported_paths: dict[str, str] = {}
    if export_artifacts and output_dir is not None:
        out_dir = Path(output_dir).expanduser().resolve() / ("anchor_plan_preview" if dry_run else "anchor_plan")
        out_dir.mkdir(parents=True, exist_ok=True)
        plan_json_path = out_dir / "anchor_plan.json"
        regions_json_path = out_dir / "safe_regions.json"
        regions_svg_path = out_dir / "safe_regions.svg"
        export_plan(
            plan_json_path,
            scene,
            effective_cam,
            result,
            regions,
            stations,
            candidates,
            include_supports=True,
            template_path=VIEWER_TEMPLATE,
        )
        export_safe_regions(scene, regions, regions_json_path, regions_svg_path)
        exported_paths = {
            "plan_json": str(plan_json_path),
            "plan_html": str(plan_json_path.with_suffix(".html")),
            "safe_regions_svg": str(regions_svg_path),
        }

    return {
        "status": result["status"],
        "dry_run": dry_run,
        "published": not dry_run,
        "statistics": result.get("statistics", {}),
        "timing_s": {"plan_and_prepare": planned - started, "export": perf_counter() - planned,
                     "total": perf_counter() - started},
        "selection_method": result.get("selection_method"),
        "audit": result.get("audit_summary"),
        "plan_revision": pub["plan_revision"],
        "map_id": map_id,
        "grid_revision_used": grid_revision,
        "object_revision_used": object_revision,
        "object_count": len(scene["objects"]),
        "anchor_count": result["anchor_count"],
        "photo_count": result["photo_count"],
        "inherited_views": pub["inherited_views"],
        "coverage_fraction": result["coverage_fraction"],
        "covered_object_ids": result["covered_object_ids"],
        "uncovered_object_ids": result["uncovered_object_ids"],
        "optimality": result["optimality"],
        "exports": exported_paths,
    }
