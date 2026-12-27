"""Single-pass live detection and conditional verification of snapshot matches."""
from __future__ import annotations

from collections.abc import Iterable
from itertools import chain, islice
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.search_artifacts import (
    create_result_dir, encode_png, search_image_fields, search_success, write_result, write_verification_pair,
)


# Only live accurate search accepts a tie. Snapshot predicates require a strict majority.
PREDICATE_THRESHOLD = 0.5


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


def _pixel_box(image: np.ndarray, bbox: Sequence[float] | None) -> list[int] | None:
    if bbox is None or len(bbox) != 4:
        return None
    h, w = image.shape[:2]
    x0, y0, x1, y1 = bbox
    # Reject empty boxes before rounding can turn them into a one-pixel hit.
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return None
    return [
        max(0, min(w, math.floor(x0 * w))),
        max(0, min(h, math.floor(y0 * h))),
        max(0, min(w, math.ceil(x1 * w))),
        max(0, min(h, math.ceil(y1 * h))),
    ]


def _rainbow_box(image: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """Draw a continuous hue cycle on a BGR copy. Right and bottom are exclusive."""
    x0, y0, x1, y1 = box
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.rectangle(mask, (x0, y0), (x1 - 1, y1 - 1), 255, 3)
    ys, xs = np.nonzero(mask)
    # Normalize each axis so wide and tall boxes get the same colors at the corners.
    dx = ((2 * xs - x0 - x1 + 1) / max(1, x1 - x0 - 1)).astype(np.float32)
    dy = ((2 * ys - y0 - y1 + 1) / max(1, y1 - y0 - 1)).astype(np.float32)
    phase = (cv2.phase(dx, dy, angleInDegrees=True).ravel() + 135) % 360
    indices = np.floor(phase * (256 / 360)).clip(0, 255).astype(np.uint8)
    marked = image.copy()
    marked[ys, xs] = cv2.applyColorMap(indices[:, None], cv2.COLORMAP_HSV)[:, 0, :]
    return marked


def verification_pair(image: np.ndarray, box: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Keep scene context in the first image and unmarked object pixels in the second."""
    x0, y0, x1, y1 = box
    return _rainbow_box(image, box), image[y0:y1, x0:x1]


def evaluate_frame(client: Any, target: str, image: np.ndarray) -> dict[str, Any]:
    """Use one joint presence and box prediction. Only snapshots need a second opinion."""
    row = dict(client.presence_and_locate(image, target), bbox_xyxy_px=None, present=None, matched=False)
    if row["image_present"] < PREDICATE_THRESHOLD:
        return row
    box = _pixel_box(image, row.get("bbox"))
    if box is not None:
        # Keep the numeric present field for clients that read the final score here.
        row.update(bbox_xyxy_px=box, present=row["image_present"], matched=True)
    return row


def _snapshot_yes(probability: float) -> bool:
    """Valen returns P(yes) for a two-way predicate. A tie is a miss."""
    return probability > 1.0 - probability


def _verify_regions(client: Any, target: str, candidates: list[tuple[dict, np.ndarray]]) -> None:
    pairs = [verification_pair(image, row["bbox_xyxy_px"]) for row, image in candidates]
    scores = client.verify_pairs_batch(pairs, target)
    for (row, _), score in zip(candidates, scores, strict=True):
        row.update(present=score, matched=_snapshot_yes(score), verification_performed=True)


def evaluate_batch(client: Any, target: str, images: Iterable[np.ndarray], *,
                   batch_size: int = 4) -> list[dict[str, Any]]:
    """Evaluate a whole latest or historical pass while keeping image memory bounded."""
    rows = []
    pending = []
    multiple = False
    source = iter(images)
    while batch := list(islice(source, batch_size)):
        answers = client.presence_and_locate_batch(batch, target)
        for image, answer in zip(batch, answers, strict=True):
            probability = answer["image_present"]
            yes = _snapshot_yes(probability)
            bbox = answer.get("bbox") if yes else None
            box = _pixel_box(image, bbox)
            row = {
                "image_present": probability, "bbox": bbox,
                "bbox_confidence": answer.get("bbox_confidence") if yes else None,
                "bbox_xyxy_px": box, "present": probability if box is not None else None,
                "matched": box is not None, "verification_performed": False,
            }
            rows.append(row)
            if box is not None:
                pending.append((row, image))

        # Keep the first hit until a second appears, even in a later batch. Once
        # there are two, every candidate in this pass needs verification.
        multiple = multiple or len(pending) > 1
        if multiple and len(pending) >= batch_size:
            _verify_regions(client, target, pending[:batch_size])
            del pending[:batch_size]
    if multiple and pending:
        _verify_regions(client, target, pending)
    return rows


def _snapshot_row(item: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    view = item["view"]
    meta = item["meta"]
    return {
        "station_index": view["station_index"],
        "yaw_index": view["yaw_index"],
        "view_status": view["status"],
        "slot": item["slot"],
        "frame_id": meta["frame_id"],
        "timestamp_ns": meta["timestamp_ns"],
        "visit_id": meta["visit_id"],
        "simulated": meta["simulated"],
        **evaluation,
    }


def _evaluate_group(client: Any, target: str, group: list[dict[str, Any]],
                    batch_size: int) -> list[dict[str, Any]]:
    images = (_read_image(item) for item in group)
    evaluations = evaluate_batch(client, target, images, batch_size=batch_size)
    return [_snapshot_row(item, row) for item, row in zip(group, evaluations, strict=True)]


def search_snapshots_in_db(
    db_path: str | Path,
    target: str,
    client: Any,
    *,
    snapshot_db_path: str | Path | None = None,
    snapshots_dir: str | Path | None = None,
    only_views: Sequence[tuple[int, int]] | None = None,
    batch_size: int = 4,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    query = target.strip()
    if not query:
        raise ValueError("Nonempty query is required")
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
            "batch_size": batch_size,
            "status": "not_found_in_snapshots" if latest_group or history_group else "no_snapshots",
            "match": None,
            "matches": [],
            "checked": audit,
        }

        rgb_png = bbox_png = None
        for status_label, group in (("found_latest", latest_group), ("found_historical", history_group)):
            matches = []
            evaluated = _evaluate_group(client, query, group, batch_size)
            for item, row in zip(group, evaluated):
                row["pass"] = status_label.removeprefix("found_")
                audit.append(row)
                if row["matched"]:
                    matches.append((row, item))
            if matches:
                ranked = sorted(
                    matches,
                    key=lambda pair: (pair[0]["present"], pair[0]["bbox_confidence"]),
                    reverse=True,
                )
                all_hits: list[dict[str, Any]] = []
                for rank_idx, (cand_row, cand_item) in enumerate(ranked):
                    c_dir = cand_item["pinned_dir"]
                    c_meta = cand_item["meta"]
                    c_box = cand_row["bbox_xyxy_px"]
                    c_xyz = estimate_3d_point_in_map(c_dir, c_box, c_meta)
                    c_files: dict[str, str] = {}
                    if rank_idx == 0:
                        # Read the pinned exposure before a concurrent refresh can replace it.
                        rgb_png = (c_dir / "rgb.png").read_bytes()
                        image = cv2.imdecode(np.frombuffer(rgb_png, dtype=np.uint8), cv2.IMREAD_COLOR)
                        marked, crop = verification_pair(image, c_box)
                        bbox_png = encode_png(marked)
                        if result_dir is not None:
                            out_rgb = result_dir / "rgb.png"
                            out_rgb.write_bytes(rgb_png)
                            views_saved = write_verification_pair(result_dir, (bbox_png, crop))
                            c_files = {"rgb_path": str(out_rgb), **views_saved}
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
        else:
            # Both passes missed. Respect only_views and choose by capture time, not view order.
            newest = max(chain(latest_group, history_group),
                         key=lambda item: item["meta"]["timestamp_ns"], default=None)
            if newest is not None:
                rgb_png = (newest["pinned_dir"] / "rgb.png").read_bytes()

    result.update(search_image_fields(rgb_png, bbox_png))
    result["success"] = search_success("visual", result)
    if result_dir is not None:
        write_result(result_dir, result)

    return result
