"""Single-exposure Valen or SigLIP2 search with same-frame depth projection."""
from __future__ import annotations

from typing import Sequence

import cv2

from falhv2.robot_adapter.models import RGBDFrame
from falhv2.search_artifacts import encode_png, export_vector_result, search_image_fields, search_success
from .raw_vision import diagnose_region_in_frame
from .vector_search.service import query_frame
from .visual_search.service import PREDICATE_THRESHOLD, evaluate_frame, project_box_center, verification_pair


def search_frame(
    frame: RGBDFrame,
    query: str,
    client,
    *,
    output_root=None,
    expected_xyz: Sequence[float] | None = None,
) -> dict:
    """Use the vector response layout, with a request-local ID and a measured point."""
    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    answer = evaluate_frame(client, query, image)
    match = None
    if answer["matched"]:
        match = {
            "evidence": "valen_frame",
            "bbox_xyxy_px": answer["bbox_xyxy_px"],
            "bbox_confidence": answer["bbox_confidence"],
            "image_present": answer["image_present"],
            "present": answer["present"],
        }
    return _frame_result(frame, image, query, match, score=answer["image_present"], method="valen_instant",
                         threshold=PREDICATE_THRESHOLD, eligible=int(bool(match)), scored=int(bool(match)),
                         output_root=output_root, expected_xyz=expected_xyz)


def search_frame_fast(frame: RGBDFrame, query: str, config: dict, *, threshold: float,
                      output_root=None, expected_xyz=None) -> dict:
    answer = query_frame(config, query, frame.rgb)
    if answer.get("status") == "busy":
        return {**answer, "success": False}
    best = answer["match"]
    match = None
    score = best["score"] if best is not None else None
    if score is not None and score > threshold:
        match = {"evidence": "siglip2_frame", "bbox_xyxy_px": best["bbox_xyxy_px"],
                 "bbox_confidence": best["bbox_confidence"]}
    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    return _frame_result(frame, image, query, match, score=score, method="siglip2_instant", threshold=threshold,
                         eligible=answer["eligible_count"], scored=answer["scored_count"],
                         output_root=output_root, expected_xyz=expected_xyz)


def _frame_result(frame, image, query, match, *, score, method, threshold, eligible, scored, output_root, expected_xyz):
    rows = []
    bbox_png = crop = None
    if match is not None:
        box = match["bbox_xyxy_px"]
        # These images are for display and export only. The live decision is final.
        marked, crop = verification_pair(image, box)
        bbox_png = encode_png(marked)
        metadata = {
            "source": "live_frame",
            "frame_id": frame.frame_id,
            "map_id": frame.map_id,
            "timestamp_ns": frame.timestamp_ns,
            "bbox_xyxy_px": box,
        }
        point = project_box_center(frame.depth_m, box, frame.intrinsics.to_dict(), frame.T_map_camera)
        rows.append({
            "key": f"instant:{frame.frame_id}",
            "id": -1,
            "state": "present",
            "label": query,
            "box": {"center": point, "size": None, "yaw": None, "partial": True},
            "presence": {**metadata, **match, "localized": point is not None},
            "score": score,
            "raw_score": score,
        })
    result = {
        "status": "ok",
        "method": method,
        "query_source": "text",
        "threshold": threshold,
        "eligible_count": eligible,
        "scored_count": scored,
        "matched_ids": [row["id"] for row in rows],
        "results": rows,
        **search_image_fields(encode_png(image), bbox_png),
    }
    result["success"] = search_success("instant", result)
    if expected_xyz is not None:
        result["region_observation"] = diagnose_region_in_frame(frame, expected_xyz)

    if output_root is not None:
        def read_evidence(ids):
            ok, data = cv2.imencode(".jpg", image)
            if not ok:
                raise OSError("Cannot encode live frame")
            return {ids[0]: (data.tobytes(), metadata)}

        pair = (bbox_png, crop) if bbox_png is not None else None
        export_vector_result(output_root, read_evidence, query, result, kind="instant", verification_pair=pair)
    return result
