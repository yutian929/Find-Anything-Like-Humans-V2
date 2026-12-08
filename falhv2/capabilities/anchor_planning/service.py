"""Anchor planning across the object and snapshot map stores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from falhv2.capabilities.anchor_planning.anchor_export import export_plan, export_safe_regions
from falhv2.capabilities.anchor_planning.planning import plan as run_planner
from falhv2.robot_adapter.models import GridData
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore


REPO_ROOT = Path(__file__).resolve().parents[3]
VIEWER_TEMPLATE = REPO_ROOT / "falhv2" / "map_maintainer" / "visualization" / "assets" / "anchor_selector.html"


def _make_planner_namespace(planner_cfg: dict[str, Any], quality_defaults: dict[str, Any]) -> SimpleNamespace:
    obs_defaults = {
        "min_in_frame_fraction": 0.8,
        "min_observation_score": 0.5,
        "min_visible_pixels": 400.0,
        "radial_inner_weight": 1.0,
        "radial_outer_weight": 0.5,
        "sample_grid": 12,
        "refinement_grid": 36,
    }
    obs_defaults.update({k: v for k, v in quality_defaults.items() if k in obs_defaults})
    return SimpleNamespace(
        OBSERVATION_DEFAULTS=obs_defaults,
        YAW_STEP_DEG=float(planner_cfg.get("yaw_step_deg", 30.0)),
        OBSERVATION_WORKERS=int(planner_cfg.get("observation_workers", 4)),
        OBSERVATION_EXECUTOR=str(planner_cfg.get("observation_executor", "processes")),
        SELECTION_TIME_LIMIT_S=planner_cfg.get("selection_time_limit_s"),
        AUDIT_SAMPLE_GRID=int(planner_cfg.get("audit_sample_grid", 96)),
        MAX_AUDIT_RETRIES=int(planner_cfg.get("max_audit_retries", 3)),
        SAME_COST_REPAIR_TIME_LIMIT_S=float(planner_cfg.get("same_cost_repair_time_limit_s", 2.0)),
    )


def plan_anchors_from_db(
    db_path: str | Path,
    *,
    snapshot_db_path: str | Path | None = None,
    snapshots_dir: str | Path | None = None,
    robot_config: dict[str, Any],
    camera_config: dict[str, Any],
    planner_cfg: dict[str, Any] | None = None,
    robot_client: Any | None = None,
    ros_cfg: dict[str, Any] | None = None,
    yaw_step_deg: float | None = None,
    selection_time_limit_s: float | None = None,
    output_dir: str | Path | None = None,
    export_artifacts: bool = True,
) -> dict[str, Any]:
    """Plan from object.db and publish anchors to snapshot.db."""
    p_cfg = dict(planner_cfg or {})
    objects = ObjectMapStore(db_path)
    snapshots = SnapshotMapStore(objects, snapshot_db_path or Path(db_path).parent / "snapshot.db", snapshots_dir)

    if p_cfg.get("sync_l2_grid_on_replan", False):
        if robot_client is None:
            raise RuntimeError("L4 anchor replan requires an L2 robot client to fetch the current grid")
        grid = GridData(**robot_client.get_occupancy_grid())
        object_summary = objects.get_world_summary()
        if (object_summary.get("present_objects") and object_summary.get("map_id")
                and grid.map_id != object_summary["map_id"]):
            raise RuntimeError("L2 grid map ID differs from saved objects; reset both maps before replanning")
        objects.upsert_grid(grid)

    inputs = objects.read_planning_inputs(states=("present",))
    scene = inputs["scene"]

    # Merge live TF/CameraInfo calibration from DB if enabled, keeping distance/quality settings from profile
    effective_cam = json.loads(json.dumps(camera_config))
    if p_cfg.get("use_live_db_camera_calibration", True) and inputs["camera_config"] is not None:
        live_cam = inputs["camera_config"]
        effective_cam["camera"] = live_cam["camera"]
        effective_cam["mount"] = live_cam["mount"]

    proj_ns = _make_planner_namespace(p_cfg, effective_cam.get("observation_quality", {}))
    result, regions, stations, candidates = run_planner(
        scene,
        robot_config,
        effective_cam,
        yaw_step_deg=yaw_step_deg,
        selection_time_limit_s=selection_time_limit_s,
        project_config=proj_ns,
    )
    scene_bytes = json.dumps(scene, sort_keys=True).encode("utf-8")
    result["map_sha256"] = hashlib.sha256(scene_bytes).hexdigest()
    result["grid_sha256"] = hashlib.sha256(
        json.dumps(scene["grid"], sort_keys=True).encode("utf-8")).hexdigest()
    result["source_objects"] = [{"id": obj["id"], "aabb": obj["aabb"]}
                                for obj in scene["objects"]]
    result["camera_sha256"] = hashlib.sha256(json.dumps(effective_cam, sort_keys=True).encode()).hexdigest()
    result["camera_config"] = effective_cam
    result["robot_sha256"] = hashlib.sha256(json.dumps(robot_config, sort_keys=True).encode()).hexdigest()

    pub = snapshots.publish_anchor_plan(
        result,
        grid_revision_used=inputs["grid_revision"],
        instance_revision_used=inputs["instance_revision"],
        map_id=inputs["map_id"],
        source_scene=scene,
        source_camera_config=inputs["camera_config"],
        source_event_id=inputs["event_id"],
    )

    exported_paths: dict[str, str] = {}
    if export_artifacts and output_dir is not None:
        out_dir = Path(output_dir).expanduser().resolve() / "anchor_plan"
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
        "plan_revision": pub["plan_revision"],
        "map_id": inputs["map_id"],
        "grid_revision_used": inputs["grid_revision"],
        "instance_revision_used": inputs["instance_revision"],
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


def import_scene_json_to_db(db_path: str | Path, scene_json_path: str | Path,
                            *, snapshot_db_path: str | Path | None = None,
                            snapshots_dir: str | Path | None = None) -> dict[str, Any]:
    """Import an offline scene into object.db for testing and planning."""
    raw = json.loads(Path(scene_json_path).read_text(encoding="utf-8"))
    grid_raw = raw["grid"]
    rows = tuple(str(r) for r in grid_raw["rows"])
    res = float(grid_raw["resolution"])
    ox, oy = float(grid_raw["origin"][0]), float(grid_raw["origin"][1])
    map_id = str(raw.get("object_map", {}).get("map_id") or raw.get("name", "imported_scene"))
    digest = hashlib.sha256(("\n".join(rows) + f"|{res:.6f}|{ox:.6f}|{oy:.6f}").encode("utf-8")).hexdigest()

    grid = GridData(
        map_id=map_id,
        revision=1,
        width=len(rows[0]),
        height=len(rows),
        resolution=res,
        origin=(ox, oy),
        rows=rows,
        content_sha256=digest,
        timestamp_ns=1_000_000_000,
    )

    globals_list = []
    for idx, obj in enumerate(raw.get("objects", ()), start=1):
        oid = str(obj["id"])
        gid = int(oid.split("-")[-1]) if oid.startswith("global-") and oid.split("-")[-1].isdigit() else idx
        if "obb" in obj and "corners_map" in obj["obb"]:
            corners = obj["obb"]["corners_map"]
        else:
            lo = obj["aabb"]["min"]
            hi = obj["aabb"]["max"]
            corners = [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        globals_list.append({"id": gid, "state": "present", "corners": corners, "geometry_version": 1})

    objects = ObjectMapStore(db_path)
    snapshots = SnapshotMapStore(objects, snapshot_db_path or Path(db_path).parent / "snapshot.db", snapshots_dir)
    objects.start_fast_session(map_id=map_id, reset_instances=True)
    snapshots.mark_all_stale("object_map_reset")
    grid_rev = objects.upsert_grid(grid)
    inst_rev = objects.publish_instances(
        {"frame_id": 1, "timestamp_ns": 1_000_000_000, "globals": globals_list},
        states=("present",),
        map_id=map_id,
    )
    return {
        "db_path": str(objects.path),
        "map_id": map_id,
        "grid_revision": grid_rev,
        "instance_revision": inst_rev,
        "imported_objects": len(globals_list),
    }
