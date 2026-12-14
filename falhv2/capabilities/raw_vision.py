"""Raw RGB-D observation access, Set-of-Mark projection, region diagnosis, and 2D-to-3D lifting."""

from __future__ import annotations

import base64
from collections import OrderedDict
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Sequence

import cv2
import numpy as np

from falhv2.robot_adapter.models import RGBDFrame, base_xy_yaw_from_transform
from .visual_search.service import project_box_center


_LIVE_FRAME_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHED_FRAMES = 16


def _cache_live_entry(frame_ref: str, entry: dict[str, Any]) -> None:
    _LIVE_FRAME_CACHE[frame_ref] = entry
    _LIVE_FRAME_CACHE.move_to_end(frame_ref)
    while len(_LIVE_FRAME_CACHE) > _MAX_CACHED_FRAMES:
        _LIVE_FRAME_CACHE.popitem(last=False)


def _encode_jpeg_data_url(bgr: np.ndarray, max_dim: int = 960) -> str:
    h, w = bgr.shape[:2]
    img = bgr
    if max(h, w) > max_dim > 0:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise OSError("Failed to encode observation image as JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def diagnose_region_in_frame(
    frame: RGBDFrame,
    expected_xyz: Sequence[float],
    *,
    radius_m: float = 0.18,
) -> dict[str, Any]:
    """Compare live measured depth against an expected 3D map coordinate to classify misses."""
    xyz = [float(v) for v in expected_xyz]
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        raise ValueError("expected_xyz must contain three finite [x, y, z] coordinates")
    t_cam_map = np.linalg.inv(np.asarray(frame.T_map_camera, dtype=np.float64))
    cam_pt = (t_cam_map @ np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64))[:3]
    z_exp = float(cam_pt[2])
    intr = frame.intrinsics
    h, w = frame.depth_m.shape[:2]
    if z_exp <= 0.05:
        return {"status": "out_of_fov", "reason": "behind_camera", "expected_depth_m": round(z_exp, 4)}
    u = float(intr.fx * cam_pt[0] / z_exp + intr.cx)
    v = float(intr.fy * cam_pt[1] / z_exp + intr.cy)
    if not (0 <= u < w and 0 <= v < h):
        return {
            "status": "out_of_fov",
            "pixel_uv": [round(u, 1), round(v, 1)],
            "expected_depth_m": round(z_exp, 4),
        }
    half_px = max(6, min(80, int(round(intr.fx * max(0.06, radius_m * 0.5) / z_exp))))
    ui, vi = int(round(u)), int(round(v))
    patch = frame.depth_m[max(0, vi - half_px) : min(h, vi + half_px + 1), max(0, ui - half_px) : min(w, ui + half_px + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size < max(4, patch.size // 4):
        return {
            "status": "depth_invalid",
            "pixel_uv": [ui, vi],
            "expected_depth_m": round(z_exp, 4),
        }
    z_meas = float(np.median(valid))
    margin_near = max(0.18, float(radius_m))
    margin_far = max(0.12, float(radius_m) * 0.75)
    if z_meas < z_exp - margin_near:
        status = "occluded_by_closer_surface"
    elif z_meas > z_exp + margin_far:
        status = "clearly_observed_empty"
    else:
        status = "surface_at_expected_depth"
    return {
        "status": status,
        "pixel_uv": [ui, vi],
        "expected_depth_m": round(z_exp, 4),
        "measured_depth_m": round(z_meas, 4),
    }


def _project_visible_objects(
    boxes: list[dict[str, Any]],
    intrinsics: dict[str, float],
    t_map_camera: np.ndarray,
    depth_m: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    h, w = int(intrinsics["height"]), int(intrinsics["width"])
    fx, fy, cx, cy = float(intrinsics["fx"]), float(intrinsics["fy"]), float(intrinsics["cx"]), float(intrinsics["cy"])
    t_cam_map = np.linalg.inv(np.asarray(t_map_camera, dtype=np.float64))
    visible: list[dict[str, Any]] = []
    for box in boxes:
        corners = np.asarray(box["corners_map"], dtype=np.float64)
        ones = np.ones((len(corners), 1), dtype=np.float64)
        cam_pts = (t_cam_map @ np.hstack([corners, ones]).T).T[:, :3]
        if np.all(cam_pts[:, 2] <= 0.1):
            continue
        in_front = cam_pts[cam_pts[:, 2] > 0.05]
        if len(in_front) < 2:
            continue
        us = fx * in_front[:, 0] / in_front[:, 2] + cx
        vs = fy * in_front[:, 1] / in_front[:, 2] + cy
        x0, y0 = int(max(0, math.floor(float(us.min())))), int(max(0, math.floor(float(vs.min()))))
        x1, y1 = int(min(w, math.ceil(float(us.max())))), int(min(h, math.ceil(float(vs.max()))))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        center_map = corners.mean(axis=0)
        center_cam = (t_cam_map @ np.array([*center_map, 1.0], dtype=np.float64))[:3]
        dist = float(np.linalg.norm(center_cam))
        if center_cam[2] <= 0.1 or dist > 6.0:
            continue
        if depth_m is not None:
            uc, vc = max(0, min(w - 1, (x0 + x1) // 2)), max(0, min(h - 1, (y0 + y1) // 2))
            patch = depth_m[max(0, vc - 4) : min(h, vc + 5), max(0, uc - 4) : min(w, uc + 5)]
            valid = patch[np.isfinite(patch) & (patch > 0.0)]
            if valid.size > 0 and float(np.median(valid)) + 0.35 < float(center_cam[2]):
                continue
        visible.append({
            "object_id": int(box["id"]),
            "bbox_xyxy_px": [x0, y0, x1, y1],
            "bbox_norm": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
            "center_map_m": [round(float(v), 4) for v in center_map],
            "distance_m": round(dist, 3),
        })
    visible.sort(key=lambda item: item["distance_m"])
    return visible[:24]


def _draw_annotations(bgr: np.ndarray, visible_objects: list[dict[str, Any]]) -> np.ndarray:
    canvas = bgr.copy()
    for item in visible_objects:
        x0, y0, x1, y1 = item["bbox_xyxy_px"]
        oid = item["object_id"]
        cv2.rectangle(canvas, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (40, 210, 80), 2)
        label = f"#{oid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 4, y0)
        cv2.rectangle(canvas, (x0, ty - th - 4), (x0 + tw + 6, ty + 2), (20, 40, 20), -1)
        cv2.putText(canvas, label, (x0 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 255, 140), 2)
    return canvas


def capture_live_view(
    registry: Any,
    *,
    annotate_objects: bool = True,
    include_base64: bool = False,
    max_image_dim: int = 960,
    frame_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Capture one fresh RGB-D frame from L2 without Valen filtering so a VLM can inspect it directly."""
    from falhv2.robot_adapter.stream import latest_rgbd_pose

    if registry.replaying:
        return {"status": "replay_unavailable", "error": "capture_live_view requires a live L2 session"}
    try:
        frame = latest_rgbd_pose(registry.system_config.l2, timeout_s=float(frame_timeout_s))
    except TimeoutError as exc:
        return {"status": "frame_unavailable", "error": str(exc)}

    frame_ref = f"live:{frame.frame_id}"
    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    intr_dict = frame.intrinsics.to_dict()
    obj_boxes = registry.objects.read_boxes()["boxes"]
    visible_objs = _project_visible_objects(obj_boxes, intr_dict, frame.T_map_camera, frame.depth_m)
    annotated = _draw_annotations(bgr, visible_objs) if annotate_objects else bgr

    obs_dir = Path(registry.outputs_dir) / "observations" / f"live_{frame.frame_id}"
    obs_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = obs_dir / "rgb.jpg"
    ann_path = obs_dir / "annotated.jpg"
    depth_path = obs_dir / "depth_m.npy"
    meta_path = obs_dir / "meta.json"

    cv2.imwrite(str(rgb_path), bgr)
    if annotate_objects:
        cv2.imwrite(str(ann_path), annotated)
    np.save(depth_path, frame.depth_m)

    bx, by, byaw = base_xy_yaw_from_transform(frame.T_map_base)
    meta = {
        "frame_ref": frame_ref,
        "frame_id": int(frame.frame_id),
        "timestamp_ns": int(frame.timestamp_ns),
        "map_id": frame.map_id,
        "intrinsics": intr_dict,
        "T_map_camera": np.asarray(frame.T_map_camera, dtype=np.float64).tolist(),
        "T_map_base": np.asarray(frame.T_map_base, dtype=np.float64).tolist(),
        "visible_objects": visible_objs,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _cache_live_entry(
        frame_ref,
        {
            "depth_m": frame.depth_m.copy(),
            "intrinsics": intr_dict,
            "T_map_camera": np.asarray(frame.T_map_camera, dtype=np.float64),
            "visible_objects": visible_objs,
            "timestamp_ns": int(frame.timestamp_ns),
            "map_id": frame.map_id,
        },
    )

    response: dict[str, Any] = {
        "status": "ok",
        "frame_ref": frame_ref,
        "frame_id": int(frame.frame_id),
        "timestamp_ns": int(frame.timestamp_ns),
        "map_id": frame.map_id,
        "image_size": {"width": int(intr_dict["width"]), "height": int(intr_dict["height"])},
        "robot_pose": {"x": round(bx, 4), "y": round(by, 4), "yaw_deg": round(math.degrees(byaw), 2)},
        "rgb_path": str(rgb_path),
        "annotated_path": str(ann_path if annotate_objects else rgb_path),
        "visible_objects": visible_objs,
    }
    if include_base64:
        response["image_base64"] = _encode_jpeg_data_url(annotated if annotate_objects else bgr, max_dim=max_image_dim)
    return response


def read_snapshot_view(
    registry: Any,
    *,
    station_index: int,
    yaw_index: int,
    slot: str = "latest",
    include_base64: bool = False,
    max_image_dim: int = 960,
) -> dict[str, Any]:
    """Read a stored anchor snapshot RGB image and pose directly (even when Valen missed it)."""
    if slot not in ("latest", "last", "first"):
        raise ValueError("slot must be 'latest', 'last', or 'first'")
    si, yi = int(station_index), int(yaw_index)
    if not registry.snapshots.snapshot_path.is_file():
        return {"status": "not_found", "error": "Snapshot database is not initialized"}

    slots_to_try = ("last", "first") if slot == "latest" else (slot,)
    resolved_slot = None
    rgb_path = None
    for cand_slot in slots_to_try:
        cand_path = registry.snapshots.snapshot_rgb_path(si, yi, cand_slot)
        if cand_path is not None:
            resolved_slot = cand_slot
            rgb_path = cand_path
            break
    if rgb_path is None or resolved_slot is None:
        return {
            "status": "not_found",
            "station_index": si,
            "yaw_index": yi,
            "requested_slot": slot,
            "error": f"No stored snapshot image for anchor ({si}, {yi})",
        }

    with sqlite3.connect(registry.snapshots.snapshot_path.as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """SELECT s.timestamp_ns, s.frame_id, s.intrinsics_json, s.T_map_camera_json, s.T_map_base_json,
                      v.status AS view_status, v.pos_x, v.pos_y, v.yaw_rad
               FROM snapshots AS s
               JOIN anchor_views AS v ON v.station_index=s.station_index
                   AND v.yaw_index=s.yaw_index AND v.plan_revision=s.plan_revision
               WHERE s.station_index=? AND s.yaw_index=? AND s.slot=?""",
            (si, yi, resolved_slot),
        ).fetchone()
    if row is None:
        return {"status": "not_found", "station_index": si, "yaw_index": yi, "error": "Snapshot metadata row missing"}

    intr = json.loads(row["intrinsics_json"])
    t_cam = np.asarray(json.loads(row["T_map_camera_json"]), dtype=np.float64)
    visible_objs = _project_visible_objects(registry.objects.read_boxes()["boxes"], intr, t_cam)
    frame_ref = f"snapshot:{si}:{yi}:{resolved_slot}"
    res: dict[str, Any] = {
        "status": "ok",
        "frame_ref": frame_ref,
        "station_index": si,
        "yaw_index": yi,
        "slot": resolved_slot,
        "view_status": str(row["view_status"]),
        "timestamp_ns": int(row["timestamp_ns"]),
        "image_size": {"width": int(intr["width"]), "height": int(intr["height"])},
        "view_pose": {
            "x": round(float(row["pos_x"]), 4),
            "y": round(float(row["pos_y"]), 4),
            "yaw_deg": round(math.degrees(float(row["yaw_rad"])), 2),
        },
        "rgb_path": str(rgb_path),
        "visible_objects": visible_objs,
    }
    if include_base64:
        bgr = cv2.imread(str(rgb_path))
        if bgr is None:
            raise OSError(f"Cannot decode snapshot image {rgb_path}")
        res["image_base64"] = _encode_jpeg_data_url(bgr, max_dim=max_image_dim)
    return res


def _load_frame_geometry(registry: Any, frame_ref: str) -> dict[str, Any]:
    if frame_ref.startswith("live:"):
        if frame_ref in _LIVE_FRAME_CACHE:
            return _LIVE_FRAME_CACHE[frame_ref]
        fid = frame_ref.split(":", 1)[1]
        if not fid.isdigit():
            raise ValueError(f"Invalid live frame_ref: {frame_ref!r}")
        obs_dir = Path(registry.outputs_dir) / "observations" / f"live_{fid}"
        meta_path = obs_dir / "meta.json"
        depth_path = obs_dir / "depth_m.npy"
        if not meta_path.is_file() or not depth_path.is_file():
            raise FileNotFoundError(f"Live frame {frame_ref} is no longer cached on disk")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "depth_m": np.load(depth_path, allow_pickle=False),
            "intrinsics": meta["intrinsics"],
            "T_map_camera": np.asarray(meta["T_map_camera"], dtype=np.float64),
            "visible_objects": meta.get("visible_objects", []),
            "timestamp_ns": int(meta["timestamp_ns"]),
        }
    if frame_ref.startswith("snapshot:"):
        parts = frame_ref.split(":")
        if len(parts) != 4 or parts[3] not in ("first", "last"):
            raise ValueError("Snapshot frame_ref must have format 'snapshot:<station>:<yaw>:<first|last>'")
        si, yi, slot = int(parts[1]), int(parts[2]), parts[3]
        with sqlite3.connect(registry.snapshots.snapshot_path.as_uri() + "?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """SELECT s.depth_relpath, s.intrinsics_json, s.T_map_camera_json, s.timestamp_ns
                   FROM snapshots AS s
                   JOIN anchor_views AS v ON v.station_index=s.station_index
                       AND v.yaw_index=s.yaw_index AND v.plan_revision=s.plan_revision
                   WHERE s.station_index=? AND s.yaw_index=? AND s.slot=?""",
                (si, yi, slot),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Snapshot {frame_ref} not found in active plan")
        root = registry.snapshots.snapshots_dir.resolve()
        depth_path = (root / str(row["depth_relpath"])).resolve()
        if not depth_path.is_relative_to(root) or not depth_path.is_file():
            raise FileNotFoundError(f"Depth file missing for {frame_ref}")
        intr = json.loads(row["intrinsics_json"])
        t_cam = np.asarray(json.loads(row["T_map_camera_json"]), dtype=np.float64)
        return {
            "depth_m": np.load(depth_path, allow_pickle=False),
            "intrinsics": intr,
            "T_map_camera": t_cam,
            "visible_objects": _project_visible_objects(registry.objects.read_boxes()["boxes"], intr, t_cam),
            "timestamp_ns": int(row["timestamp_ns"]),
        }
    raise ValueError("frame_ref must start with 'live:' or 'snapshot:'")


def localize_box_3d(
    registry: Any,
    *,
    frame_ref: str,
    bbox_norm: Sequence[float] | None = None,
    bbox_xyxy_px: Sequence[int] | None = None,
    object_id: int | None = None,
) -> dict[str, Any]:
    """Project a VLM-detected 2D bounding box (or visible object ID) into 3D map coordinates."""
    provided = sum(x is not None for x in (bbox_norm, bbox_xyxy_px, object_id))
    if provided != 1:
        raise ValueError("Provide exactly one of bbox_norm, bbox_xyxy_px, or object_id")
    geom = _load_frame_geometry(registry, frame_ref)
    depth_m: np.ndarray = geom["depth_m"]
    intr: dict[str, Any] = geom["intrinsics"]
    t_cam: np.ndarray = geom["T_map_camera"]
    h, w = depth_m.shape[:2]

    if object_id is not None:
        oid = int(object_id)
        vis = next((o for o in geom["visible_objects"] if o["object_id"] == oid), None)
        if vis is not None:
            box_px = list(vis["bbox_xyxy_px"])
        else:
            raw_box = next((b for b in registry.objects.read_boxes()["boxes"] if int(b["id"]) == oid), None)
            if raw_box is None:
                return {"status": "object_not_found", "object_id": oid, "frame_ref": frame_ref}
            corners = np.asarray(raw_box["corners_map"], dtype=np.float64)
            center = [round(float(v), 4) for v in corners.mean(axis=0)]
            return {
                "status": "ok",
                "frame_ref": frame_ref,
                "timestamp_ns": geom["timestamp_ns"],
                "localized": True,
                "map_xyz_m": center,
                "matched_object_id": oid,
                "source": "object_db_box",
            }
    elif bbox_norm is not None:
        vals = [float(v) for v in bbox_norm]
        if len(vals) != 4 or not all(math.isfinite(v) for v in vals):
            raise ValueError("bbox_norm must be [x0, y0, x1, y1]")
        scale = 1000.0 if any(v > 1.5 for v in vals) else 1.0
        nx0, ny0, nx1, ny1 = (v / scale for v in vals)
        box_px = [
            max(0, min(w, int(math.floor(nx0 * w)))),
            max(0, min(h, int(math.floor(ny0 * h)))),
            max(0, min(w, int(math.ceil(nx1 * w)))),
            max(0, min(h, int(math.ceil(ny1 * h)))),
        ]
    else:
        vals_px = [int(v) for v in bbox_xyxy_px]  # type: ignore[arg-type]
        if len(vals_px) != 4:
            raise ValueError("bbox_xyxy_px must be [x0, y0, x1, y1]")
        box_px = vals_px

    xyz = project_box_center(depth_m, box_px, intr, t_cam)
    matched_oid = None
    if xyz is not None:
        pt = np.asarray(xyz, dtype=np.float64)
        best_d = 0.45
        for box in registry.objects.read_boxes()["boxes"]:
            corners = np.asarray(box["corners_map"], dtype=np.float64)
            lo, hi = corners.min(axis=0) - 0.08, corners.max(axis=0) + 0.08
            if np.all((pt >= lo) & (pt <= hi)):
                d = float(np.linalg.norm(pt - corners.mean(axis=0)))
                if d < best_d:
                    best_d = d
                    matched_oid = int(box["id"])

    return {
        "status": "ok" if xyz is not None else "depth_unreliable",
        "frame_ref": frame_ref,
        "timestamp_ns": geom["timestamp_ns"],
        "bbox_xyxy_px": box_px,
        "localized": xyz is not None,
        "map_xyz_m": xyz,
        "matched_object_id": matched_oid,
    }
