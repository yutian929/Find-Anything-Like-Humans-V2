"""Offline scan -> region plan, comparable per-object check and portable viewer."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from falhv2.config import anchor_observation_quality
from falhv2.robot_adapter.models import GridData
from .anchor_verification import audit_observations, dense_observer
from .observation_model import BoxObserver, PointCamera, default_ray_backend
from .planning import plan
from .region_geometry import planes, render_depth, screen_boxes
from .region_planner import plan_regions
from .regions_extractor import GridMap
from .service import _make_planner_namespace, scene_from_boxes


def read_scan(path):
    root = Path(path).expanduser().resolve()
    if (root / "plan-anchors").is_dir():
        root = root / "plan-anchors"
    filename = root / "input.json.gz"
    raw = filename.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    checksum = (root / "input.sha256").read_text().split()
    if not checksum or digest != checksum[0]:
        raise ValueError("Archived scan checksum mismatch")
    data = json.loads(gzip.decompress(raw))
    scene = scene_from_boxes(GridData(**data["grid"]), data)
    if hashlib.sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest() != data["scene_sha256"]:
        raise ValueError("Archived scene checksum mismatch")
    return scene, data, digest


def _object_check(result, scene, data, planner, safe):
    """Measure both plans using the original solid-AABB detector and dense ray grid."""
    cam = {**data["camera"], "observation_quality": anchor_observation_quality(planner)}
    baseline, *_ = plan(scene, data["robot"], cam, station_spacing_m=data["station_spacing_m"],
                        project_config=_make_planner_namespace(planner))
    targets = scene["objects"]
    ref = BoxObserver(PointCamera(cam), targets, ray_backend=default_ray_backend())
    dense = dense_observer(ref, targets, sample_grid=planner["audit_sample_grid"])
    # Compare the exact selected camera poses, including objects outside the intended regions.
    rows = []
    grid = GridMap.from_scene(scene)
    retained = dict(anchor_count=0, photo_count=0)
    retained_ids = set()
    for selection in (baseline, result):
        copied = {"anchors": [dict(position=a["position"], observations=[
            dict(yaw_rad=v["yaw_rad"], object_ids=[]) for v in a["observations"]
        ]) for a in selection["anchors"]], "covered_object_ids": []}
        audit = audit_observations(copied, targets, dense)
        rows.append(dict(anchor_count=selection["anchor_count"], photo_count=selection["photo_count"],
                         strict_object_ids=audit["covered_object_ids"],
                         strict_object_count=len(audit["covered_object_ids"])))
        for a, measured in zip(selection["anchors"], copied["anchors"]):
            if selection is baseline:
                if not safe[grid.world_to_cell(*a["position"])]:
                    continue
                retained["anchor_count"] += 1
                retained["photo_count"] += len(a["observations"])
            for v, source in zip(a["observations"], measured["observations"]):
                ids = sorted(k for k, m in source["high_density_object_metrics"].items() if m["qualified"])
                if selection is baseline:
                    retained_ids.update(ids)
                else:
                    v["strict_object_ids"] = ids
    retained.update(strict_object_ids=sorted(retained_ids), strict_object_count=len(retained_ids))
    return dict(object_plan=rows[0], object_plan_filtered=retained,
                region_plan=rows[1], object_spacing_m=data["station_spacing_m"],
                audit_grid=dense.settings.sample_grid, object_plan_all_components=True)


def _floor(grid, safe):
    """Retain the full occupancy grid. Unknown cells are implicit between runs."""
    height, width = safe.shape
    runs = []
    cells = np.frombuffer("".join(grid["rows"]).encode("ascii"), dtype=np.uint8).reshape(safe.shape).copy()
    cells[safe] = ord("s")
    for y, row in enumerate(cells[::-1]):
        cuts = np.r_[0, np.flatnonzero(row[1:] != row[:-1])+1, width]
        runs.extend([int(x), int(end), y, chr(row[x])] for x, end in zip(cuts, cuts[1:]) if row[x] != ord("?"))
    return dict(origin=grid["origin"], resolution=grid["resolution"], width=width, height=height,
                runs_bottom_up=runs)


def _viewer_data(result, scene, safe):
    """The camera inset displays the exact audit ray owners, not a photograph."""
    params = result["parameters"]
    cfg = params["plan-anchors"]["region_planning"]
    camera = PointCamera({**params["camera"], "observation_quality": anchor_observation_quality(params["plan-anchors"])})
    views = [v for a in result["anchors"] for v in a["observations"]]
    origins = np.array([v["optical_center"] for v in views]).reshape(-1, 3)
    rotations = np.array([v["optical_rotation"] for v in views]).reshape(-1, 3, 3)
    boxes = [np.asarray(o["obb"]["corners_map"]) for o in scene["objects"]]
    _, _, rects = screen_boxes(camera, boxes, origins, rotations, cfg)
    faces = [planes(b) for b in boxes]
    images = []
    for o, r, bounds in zip(origins, rotations, rects):
        frame = render_depth(camera, o, r, faces, bounds, cfg["audit_width"])
        ids = frame.owner.ravel()
        cuts = np.r_[0, np.flatnonzero(np.diff(ids))+1, ids.size]
        runs = np.column_stack((ids[cuts[:-1]], np.diff(cuts))).ravel().tolist()
        images.append(dict(height=frame.owner.shape[0], width=frame.owner.shape[1], runs=runs))
    return {**result, "floor": _floor(scene["grid"], safe),
            "images": images}


def export_scan(result, scene, safe, output):
    template = Path(__file__).with_name("region_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(_viewer_data(result, scene, safe), ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).replace("<", "\\u003c")
    html = template.replace("__REGION_DATA__", payload)
    output = Path(output).expanduser().resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output/"region_plan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                       allow_nan=False)+"\n", encoding="utf-8")
    (output/"parameters.yaml").write_text(yaml.safe_dump(result["parameters"], sort_keys=False,
                                                          allow_unicode=True), encoding="utf-8")
    (output/"index.html").write_text(html, encoding="utf-8")
    return str(output/"index.html")


def run_scan(scan, planner, *, output_dir=None, export=True, station_spacing_m=None,
             yaw_step_deg=None, selection_time_limit_s=None):
    scene, data, digest = read_scan(scan)
    cfg = deepcopy(planner)
    if "region_planning" not in cfg:
        raise ValueError("Configure plan-anchors.region_planning in L4_capabilities.yaml")
    for name, value in (("station_spacing_m", station_spacing_m), ("yaw_step_deg", yaw_step_deg)):
        if value is not None:
            cfg["region_planning"][name] = value
    if selection_time_limit_s is not None:
        cfg["selection_time_limit_s"] = selection_time_limit_s
    result, safe = plan_regions(scene, data["robot"], data["camera"], data["pose"], cfg)
    result.update(schema_version=1, dry_run=True, published=False,
                  source=dict(captured=data["captured"], map_id=data["map_id"], input_sha256=digest,
                              scene_sha256=data["scene_sha256"], object_revision=data["object_revision"],
                              grid_sha256=data["grid"]["content_sha256"]),
                  parameters={"plan-anchors": cfg, "camera": data["camera"], "robot": data["robot"],
                              "pose": data["pose"], "resolution_m": scene["grid"]["resolution"]})
    result["comparison"] = _object_check(result, scene, data, cfg, safe)
    summary = {k: v for k, v in result.items() if k not in {
        "regions", "objects", "anchors", "parameters", "optimization", "visible_member_ids",
        "covered_region_ids", "comparison"}}
    for key in ("object_plan", "object_plan_filtered", "region_plan"):
        summary[key] = {k: v for k, v in result["comparison"][key].items() if k != "strict_object_ids"}
    if export:
        out = output_dir or Path("outputs/region_plans") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        summary["viewer"] = export_scan(result, scene, safe, out)
    return summary
