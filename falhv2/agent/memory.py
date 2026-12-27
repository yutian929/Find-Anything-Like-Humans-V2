"""Task-local hypotheses from the native snapshot ranking. Never writes to the maps."""

import math


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1]) if box else 0


def candidates(matches, limits):
    """Preserve native order and every eligible view. Group locations, not observations."""
    groups = []
    result = []
    for i, m in enumerate(matches[: limits["max_candidates"]], 1):
        xyz = m.get("map_xyz_m_estimate")
        k = next(
            (
                j
                for j, g in enumerate(groups)
                if xyz
                and g
                and math.dist(xyz[:2], g[:2]) <= limits["same_instance_xy_m"]
                and abs(xyz[2] - g[2]) <= limits["same_instance_z_m"]
            ),
            None,
        )
        if k is None:
            k = len(groups)
            groups.append(xyz)
        result.append(
            dict(
                id="V" + str(i),
                group="G" + str(k + 1),
                station=m["station_index"],
                yaw=m["yaw_index"],
                frame=m["frame_id"],
                slot=m["slot"],
                score=round(m["present"], 4),
                pixels=area(m["bbox_xyxy_px"]),
                box=m["bbox_xyxy_px"],
                xyz=xyz,
            )
        )
    return result


def reject_view(used, candidate, width, height, limits, adds_context=False):
    if used["group"] != candidate["group"] or adds_context or not candidate.get("box"):
        return None
    l, t, r, b = candidate["box"]
    if (
        min(l, t, width - r, height - b) <= limits["border_px"]
        and candidate["pixels"] < used["pixels"]
    ):
        return "同一候选贴边截断，细节更少且没有新的参照物"
    if candidate["pixels"] < used["pixels"] * limits["min_detail_ratio"]:
        return "同一候选分辨率不足，且没有新的参照物"
    return None
