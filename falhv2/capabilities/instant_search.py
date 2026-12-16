"""Single-exposure Valen search. No map store or snapshot reader is required."""
from __future__ import annotations

from typing import Sequence

import cv2

from falhv2.robot_adapter.models import RGBDFrame
from falhv2.search_artifacts import export_vector_result
from .raw_vision import diagnose_region_in_frame
from .visual_search.service import PREDICATE_THRESHOLD, evaluate_batch, project_box_center, verification_pair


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
    answer, = evaluate_batch(client, query, [image])
    box = answer["bbox_xyxy_px"]
    rows = []
    metadata = {
        "source": "live_frame",
        "frame_id": frame.frame_id,
        "map_id": frame.map_id,
        "timestamp_ns": frame.timestamp_ns,
        "bbox_xyxy_px": box,
    }
    if answer["matched"]:
        point = project_box_center(frame.depth_m, box, frame.intrinsics.to_dict(), frame.T_map_camera)
        rows.append({
            "key": f"instant:{frame.frame_id}",
            "id": -1,
            "state": "present",
            "label": query,
            "box": {"center": point, "size": None, "yaw": None, "partial": True},
            "presence": {
                **metadata,
                "evidence": "valen_verified",
                "localized": point is not None,
                "bbox_confidence": answer["bbox_confidence"],
                "image_present": answer["image_present"],
                "present": answer["present"],
            },
            "score": answer["present"],
            "raw_score": answer["present"],
        })
    result = {
        "status": "ok",
        "method": "valen_instant",
        "query_source": "text",
        "threshold": PREDICATE_THRESHOLD,
        "eligible_count": len(rows),
        "scored_count": len(rows),
        "matched_ids": [row["id"] for row in rows],
        "results": rows,
    }
    if expected_xyz is not None:
        result["region_observation"] = diagnose_region_in_frame(frame, expected_xyz)
    if output_root is not None:
        def read_evidence(ids):
            ok, data = cv2.imencode(".jpg", image)
            if not ok:
                raise OSError("Cannot encode live frame")
            return {ids[0]: (data.tobytes(), metadata)}

        pair = verification_pair(image, box) if rows else None
        export_vector_result(output_root, read_evidence, query, result, kind="instant", verification_pair=pair)
    return result
