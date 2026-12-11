"""Measure overlapping SAM2 masks and reject redundant unions before assigning pixels."""

import cv2
import numpy as np


def _intersection_area(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def contained_surface(box, names, boxes):
    # Suppress explicit surface descriptions only when the detector also
    # names their owner at this location. A separate item such as a table
    # lamp can occupy the same pixels and must retain its own proposal.
    words = box["label"].casefold().split()
    if len(words) < 2 or words[-1] not in {"top", "surface"}:
        return False
    owner = " ".join(words[:-1])
    xyxy = box["xyxy"]
    area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
    return any((name == owner or name.endswith(" " + owner))
               and _intersection_area(xyxy, other["xyxy"]) >= 0.90 * area
               for name, other in zip(names, boxes))


def _mask_intersections(masks, bounds):
    intersections = np.zeros((len(masks), len(masks)), dtype=np.int32)
    if not len(bounds):
        return intersections
    bounds = np.asarray(bounds)
    starts, ends = bounds[:, :2], bounds[:, 2:]
    top_left = np.maximum(starts[:, None], starts)
    bottom_right = np.minimum(ends[:, None], ends)
    overlapping = np.all(top_left < bottom_right, axis=2)
    for i, j in zip(*np.nonzero(np.tril(overlapping, k=-1))):
        left, top = top_left[i, j]
        right, bottom = bottom_right[i, j]
        roi = np.s_[top:bottom, left:right]
        overlap = np.count_nonzero(masks[i][roi] & masks[j][roi])
        intersections[i, j] = intersections[j, i] = overlap
    return intersections


def _redundant_unions(masks, bounds, areas, intersections):
    duplicates = {}
    order = np.argsort(areas, kind="stable")
    for parent in order:
        area = areas[parent]
        covered = intersections[parent]
        candidates = np.flatnonzero((covered >= 0.08 * area) & (areas > 0)
                                    & (areas <= 0.85 * area) & (covered >= 0.93 * areas))
        if len(candidates) < 2:
            continue
        x0, y0, x1, y1 = bounds[parent]
        roi = np.s_[y0:y1, x0:x1]
        union = np.zeros_like(masks[parent][roi])
        children = []
        for child in sorted(candidates, key=lambda index: -covered[index]):
            if child in duplicates or any(intersections[child, other] > 0.15 * min(areas[child], areas[other])
                                          for other in children):
                continue
            union |= masks[child][roi]
            children.append(child)
        coverage = np.count_nonzero(union & masks[parent][roi]) / area
        if len(children) >= 2 and coverage >= 0.93:
            duplicates[parent] = (children, coverage)
    return duplicates


def audit_mask_overlaps(detections, masks, scores, *, deduplicate):
    image_masks = masks.view(np.uint8)
    areas = np.asarray([cv2.countNonZero(mask) for mask in image_masks], dtype=np.int32)
    bounds = [(x, y, x + w, y + h) for x, y, w, h in map(cv2.boundingRect, image_masks)]
    intersections = _mask_intersections(masks, bounds)
    duplicates = _redundant_unions(masks, bounds, areas, intersections) if deduplicate else {}
    keep = [i for i in range(len(masks)) if i not in duplicates]
    ids = {i: final_id for final_id, i in enumerate(keep, start=1)}
    proposals = [box["proposal_id"] for box in detections]
    overlaps = []
    for i, j in zip(*np.nonzero(np.triu(intersections, k=1))):
        pixels = int(intersections[i, j])
        overlaps.append({"proposal_ids": [proposals[i], proposals[j]], "instance_ids": [ids.get(i), ids.get(j)],
                         "overlap_pixels": pixels,
                         "overlap_fractions": [pixels / int(areas[i]), pixels / int(areas[j])]})
    rejected = [
        {"reason": "redundant_mask_union", "proposal_id": proposals[i], "xyxy": detections[i]["xyxy"],
         "covered_by_proposal_ids": [proposals[child] for child in children],
         "union_coverage": coverage}
        for i, (children, coverage) in duplicates.items()
    ]
    if not rejected:
        return detections, masks, scores, overlaps, rejected
    return [detections[i] for i in keep], masks[keep], scores[keep], overlaps, rejected
