"""Two-stage Valen post-retrieval over snapshot.db images."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.search_artifacts import create_result_dir, write_result


def estimate_3d_point_in_map(pinned_dir: Path, box_xyxy: Sequence[int], meta: dict[str, Any]) -> list[float] | None:
    depth = np.load(pinned_dir / "depth_m.npy", allow_pickle=False)
    return project_box_center(depth, box_xyxy, meta["intrinsics"], meta["T_map_camera"])


def project_box_center(depth: np.ndarray, box_xyxy: Sequence[int], intrinsics: dict,
                       T_map_camera) -> list[float] | None:
    """Estimate a visible surface point with depth and pose from the same exposure."""
    h, w = depth.shape[:2]
    x0, y0, x1, y1 = (
        max(0, min(w, int(box_xyxy[0]))),
        max(0, min(h, int(box_xyxy[1]))),
        max(0, min(w, int(box_xyxy[2]))),
        max(0, min(h, int(box_xyxy[3]))),
    )
    if x1 <= x0 or y1 <= y0:
        return None
    u, v = (x0 + x1 - 1) // 2, (y0 + y1 - 1) // 2
    dx, dy = max(1, (x1 - x0) // 8), max(1, (y1 - y0) // 8)
    patch = depth[max(0, v - dy) : min(h, v + dy + 1), max(0, u - dx) : min(w, u + dx + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size < max(3, patch.size // 2):
        return None
    z = float(np.median(valid))
    if float(np.percentile(valid, 90) - np.percentile(valid, 10)) > max(0.15, z * 0.15):
        return None
    k = intrinsics
    cam_pt = np.array([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z, 1.0], dtype=np.float64)
    world_pt = (np.asarray(T_map_camera, dtype=np.float64) @ cam_pt)[:3]
    return [round(float(val), 4) for val in world_pt]


def _read_image(item: dict[str, Any]) -> np.ndarray:
    pinned_dir: Path = item["pinned_dir"]
    image = cv2.imread(str(pinned_dir / "rgb.png"))
    if image is None:
        raise OSError(f"Cannot read snapshot image: {pinned_dir / 'rgb.png'}")
    return image


def inspection_crop(image: np.ndarray, answer: dict[str, Any], predicate_min: float,
                    bbox_min: float) -> tuple[list[int], np.ndarray | None]:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = answer["bbox"]
    box = [
        max(0, min(w, math.floor(x0 * w))),
        max(0, min(h, math.floor(y0 * h))),
        max(0, min(w, math.ceil(x1 * w))),
        max(0, min(h, math.ceil(y1 * h))),
    ]
    crop = None
    if answer["present"] >= predicate_min and answer["bbox_confidence"] >= bbox_min and box[2] > box[0] and box[3] > box[1]:
        crop = image[box[1] : box[3], box[0] : box[2]]
    return box, crop


def _inspection_row(item: dict[str, Any], image: np.ndarray, answer: dict[str, Any],
                    predicate_min: float, bbox_min: float) -> tuple[dict[str, Any], np.ndarray | None]:
    view = item["view"]
    meta = item["meta"]
    box, crop = inspection_crop(image, answer, predicate_min, bbox_min)
    row = {
        "station_index": view["station_index"],
        "yaw_index": view["yaw_index"],
        "view_status": view["status"],
        "slot": item["slot"],
        "frame_id": meta["frame_id"],
        "timestamp_ns": meta["timestamp_ns"],
        "visit_id": meta["visit_id"],
        "simulated": meta["simulated"],
        **answer,
        "bbox_xyxy_px": box,
        "crop_choice": None,
    }
    return row, crop


def _evaluate_item(client: Any, target: str, item: dict[str, Any], predicate_min: float, bbox_min: float) -> dict[str, Any]:
    image = _read_image(item)
    row, crop = _inspection_row(item, image, client.inspect(image, target), predicate_min, bbox_min)
    if crop is not None:
        row["crop_choice"] = client.verify(crop, target)
    return row


def _evaluate_group(client: Any, target: str, group: list[dict[str, Any]],
                    predicate_min: float, bbox_min: float, batch_size: int) -> list[dict[str, Any]]:
    if not callable(getattr(client, "inspect_batch", None)) or not callable(getattr(client, "verify_batch", None)):
        return [_evaluate_item(client, target, item, predicate_min, bbox_min) for item in group]
    rows: list[dict[str, Any]] = []
    for offset in range(0, len(group), batch_size):
        items = group[offset:offset + batch_size]
        images = [_read_image(item) for item in items]
        inspections = client.inspect_batch(images, target)
        if len(inspections) != len(items):
            raise ValueError("Valen inspection batch returned the wrong number of answers")
        crops, crop_indices = [], []
        chunk_rows = []
        for index, (item, image, answer) in enumerate(zip(items, images, inspections)):
            row, crop = _inspection_row(item, image, answer, predicate_min, bbox_min)
            chunk_rows.append(row)
            if crop is not None:
                crops.append(crop)
                crop_indices.append(index)
        if crops:
            choices = client.verify_batch(crops, target)
            if len(choices) != len(crops):
                raise ValueError("Valen verification batch returned the wrong number of answers")
            for index, choice in zip(crop_indices, choices):
                chunk_rows[index]["crop_choice"] = choice
        rows.extend(chunk_rows)
    return rows


def search_snapshots_in_db(
    db_path: str | Path,
    target: str,
    client: Any,
    *,
    snapshot_db_path: str | Path | None = None,
    snapshots_dir: str | Path | None = None,
    predicate_min: float = 0.65,
    bbox_min: float = 0.50,
    only_views: Sequence[tuple[int, int]] | None = None,
    batch_size: int = 4,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    query = target.strip()
    if not query or not (0.0 <= predicate_min <= 1.0 and 0.0 <= bbox_min <= 1.0):
        raise ValueError("Nonempty query and thresholds in [0, 1] are required")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    objects = ObjectMapStore(db_path)
    db = SnapshotMapStore(objects, snapshot_db_path or Path(db_path).parent / "snapshot.db", snapshots_dir)
    audit: list[dict[str, Any]] = []

    result_dir = create_result_dir(output_root, "visual", query) if output_root is not None else None

    with db.pin_snapshots_for_search(only_views=only_views) as (plan_info, views, latest_group, history_group):
        unvisited = [[v["station_index"], v["yaw_index"]] for v in views if v["status"] == "unvisited"]
        stale = [[v["station_index"], v["yaw_index"]] for v in views if v["status"] == "stale"]

        result: dict[str, Any] = {
            "query": query,
            "model": getattr(client, "model", "valen"),
            "map_id": plan_info["map_id"],
            "plan_revision": plan_info["plan_revision"],
            "planned_views": len(views),
            "evaluated_latest_views": len(latest_group),
            "unvisited_views": unvisited,
            "stale_views": stale,
            "pending_views": unvisited + stale,
            "predicate_min": predicate_min,
            "bbox_min": bbox_min,
            "batch_size": batch_size,
            "status": "not_found_in_snapshots" if latest_group else "no_snapshots",
            "match": None,
            "matches": [],
            "checked": audit,
        }

        for status_label, group in (("found_latest", latest_group), ("found_historical", history_group)):
            matches = []
            evaluated = _evaluate_group(client, query, group, predicate_min, bbox_min, batch_size)
            for item, row in zip(group, evaluated):
                row["pass"] = status_label.removeprefix("found_")
                audit.append(row)
                if row["crop_choice"] == "match":
                    matches.append((row, item))
            if matches:
                ranked = sorted(
                    matches,
                    key=lambda pair: (pair[0]["visibility"], pair[0]["present"], pair[0]["bbox_confidence"]),
                    reverse=True,
                )
                all_hits: list[dict[str, Any]] = []
                for rank_idx, (cand_row, cand_item) in enumerate(ranked):
                    c_dir = cand_item["pinned_dir"]
                    c_meta = cand_item["meta"]
                    c_box = cand_row["bbox_xyxy_px"]
                    c_xyz = estimate_3d_point_in_map(c_dir, c_box, c_meta)
                    c_files: dict[str, str] = {}
                    if result_dir is not None and rank_idx == 0:
                        rgb_bytes = (c_dir / "rgb.png").read_bytes()
                        out_rgb = result_dir / "rgb.png"
                        out_bbox = result_dir / "bbox.png"
                        out_rgb.write_bytes(rgb_bytes)
                        marked = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        cv2.rectangle(marked, (c_box[0], c_box[1]), (max(c_box[0], c_box[2] - 1), max(c_box[1], c_box[3] - 1)), (0, 200, 255), 3)
                        cv2.imwrite(str(out_bbox), marked)
                        c_files = {"rgb_path": str(out_rgb), "bbox_path": str(out_bbox)}
                    all_hits.append({
                        **cand_row,
                        "map_xyz_m_estimate": c_xyz,
                        "T_map_base": c_meta["T_map_base"],
                        "rgb_sha256": c_meta["rgb_sha256"],
                        **c_files,
                    })
                result["status"] = status_label
                result["match"] = all_hits[0]
                result["matches"] = all_hits
                break

    if result_dir is not None:
        write_result(result_dir, result)

    return result
