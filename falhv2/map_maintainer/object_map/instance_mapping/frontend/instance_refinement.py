"""Separate foreground layers, remove structural masks and check large box support."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .instance_geometry import _box_coordinates
from .rgbd import inverse_intrinsics


@dataclass(frozen=True)
class RefinementSettings:
    enabled: bool = True
    floor_z_m: float = 0.0
    floor_distance_m: float = 0.055
    layer_separation_m: float = 0.20
    large_box_m: float = 1.15
    deduplicate_masks: bool = True
    check_depth_agreement: bool = True

    def __post_init__(self):
        for name in ("enabled", "deduplicate_masks", "check_depth_agreement"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"instance_refinement.{name} must be true or false")
        if not np.isfinite(self.floor_z_m):
            raise ValueError("instance_refinement.floor_z_m must be finite")
        for name in ("floor_distance_m", "layer_separation_m", "large_box_m"):
            if not 0 < getattr(self, name) < np.inf:
                raise ValueError(f"instance_refinement.{name} must be finite and positive")


_FIXED = frozenset({"wall", "floor", "flooring", "ceiling", "window", "bay window", "floor window",
                    "window frame", "windowpane", "railing", "balustrade"})
_SCENES = frozenset({"office", "workshop", "dormitory", "laboratory", "room", "facility"})


def _structural_label(label, box_fraction, mask_fraction):
    label = label.casefold().strip()
    if (label in _FIXED or label.endswith((" wall", " floor", " ceiling"))) and mask_fraction >= 0.008:
        return "structural_proposal"
    if label and label.split()[-1] in _SCENES and box_fraction >= 0.12 and mask_fraction >= 0.012:
        return "scene_proposal"
    return None


def _sample_world(depth, camera, limits):
    y, x = np.indices(depth[::4, ::4].shape, dtype=np.float32)
    pixels = np.stack((x * 4, y * 4, np.ones_like(x)), axis=-1)
    depth = depth[::4, ::4]
    valid = np.isfinite(depth) & (depth >= limits[0]) & (depth <= limits[1])
    rays = pixels @ inverse_intrinsics(camera.K).astype(np.float32).T
    pose = camera.target_from_camera.astype(np.float32)
    xyz = (rays * np.where(valid, depth, 0)[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    return xyz, valid


def _structural_surface(sampled, xyz, valid, lab, mask_fraction, settings):
    sampled_valid = sampled & valid
    points = xyz[sampled_valid]
    if len(points) < 90:
        return None
    # Calibrated gravity and floor height distinguish floors from tabletops.
    on_floor = np.abs(points[:, 2] - settings.floor_z_m) <= settings.floor_distance_m
    if on_floor.mean() >= 0.84:
        _, (width, length), _ = cv2.minAreaRect(np.ascontiguousarray(points[on_floor, :2]))
        if width * length >= 0.30:
            return "floor_plane"
    if mask_fraction < 0.045 or np.ptp(points[:, 2]) < 0.85:
        return None

    center = np.mean(points, axis=0)
    shifted = points - center
    _, axes = np.linalg.eigh(shifted.T @ shifted / len(points))
    normal = axes[:, 0]
    if abs(normal[2]) > 0.25:
        return None
    plane = np.abs(shifted @ normal) <= 0.050
    if plane.mean() < 0.87:
        return None
    tangent = np.array([-normal[1], normal[0]], dtype=np.float32)
    if np.ptp(points[plane, :2] @ tangent) < 1.10:
        return None
    # The wall plane must continue into surrounding image pixels; a self-contained cabinet can be equally flat.
    ring = cv2.dilate(sampled.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)).astype(bool) & ~sampled & valid
    exterior = xyz[ring]
    if len(exterior) < 100:
        return None
    wall_match = np.abs((exterior - center) @ normal) <= 0.055
    if wall_match.mean() < 0.58:
        return None
    # A flush panel may have the same median color as the surrounding wall.
    # Look *across* its boundary for a coherent seam or a break in the plane.
    # A background segment needs positive continuation along most of its rim.
    ring_on_plane = np.zeros(sampled.shape, dtype=bool)
    ring_on_plane[ring] = wall_match
    return "wall_plane" if _continuous_boundary(sampled_valid, ring, ring_on_plane, lab) else None


def _continuous_boundary(inside, outside, on_plane, lab):
    pairs = matching = 0
    for inner, outer in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
        crossing = (inside[inner] & outside[outer]) | (outside[inner] & inside[outer])
        n = np.count_nonzero(crossing)
        if n:
            diff = lab[inner][crossing].astype(np.int16) - lab[outer][crossing]
            same_depth = on_plane[inner][crossing] | on_plane[outer][crossing]
            same_color = np.einsum("ij,ij->i", diff, diff, dtype=np.int32) <= 16**2
            matching += np.count_nonzero(same_depth & same_color)
            pairs += n
    return pairs >= 40 and matching >= 0.85 * pairs


def _depth_layers(depth, raw, mask, minimum_separation):
    # Work on a sampled crop; require a sparsely populated gap and confirmation in the original sensor depth.
    sampled = mask[::2, ::2]
    z = depth[::2, ::2][sampled]
    r = raw[::2, ::2][sampled]
    valid = np.isfinite(z) & (z > 0.1) & (z < 20)
    z, r = z[valid], r[valid]
    if len(z) < 300:
        return None
    lo, med, hi = np.quantile(z, [0.05, 0.5, 0.95])
    gap = minimum_separation + 0.028 * med
    if hi - lo < 1.6 * gap:
        return None
    step = 0.035 + 0.004 * med
    count = max(8, int(np.ceil((hi - lo) / step)))
    hist, edges = np.histogram(z, bins=count, range=(lo, hi))
    smoothed = np.convolve(hist, [1, 2, 1], mode="same")
    peaks_left = np.maximum.accumulate(smoothed)
    peaks_right = np.maximum.accumulate(smoothed[::-1])[::-1]
    low_density = smoothed <= 0.16 * np.minimum(peaks_left, peaks_right)
    cumulative = np.cumsum(hist) + round(0.05 * len(z))
    candidates = np.flatnonzero(low_density & (cumulative >= 0.12 * len(z)) & (cumulative <= 0.84 * len(z)))
    if not len(candidates):
        return None
    # Cut near the front side of a low-density band to exclude interpolation into the gap.
    bands = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
    best = None
    for band in bands:
        start, end = edges[band[0]], edges[band[-1] + 1]
        cut = start + 0.25 * (end - start)
        near, far = z < cut, z >= cut
        if min(np.count_nonzero(near), np.count_nonzero(far)) < max(65, 0.12 * len(z)):
            continue
        separation = float(np.quantile(z[far], 0.10) - np.quantile(z[near], 0.90))
        if separation < gap:
            continue
        raw_valid = np.isfinite(r) & (r > 0.1)
        raw_near, raw_far = r[near & raw_valid], r[far & raw_valid]
        if min(len(raw_near), len(raw_far)) < 45:
            continue
        raw_sep = np.median(raw_far) - np.median(raw_near)
        confirmations = ((raw_near < cut).mean(), (raw_far >= cut).mean())
        if raw_sep < 0.8 * gap or min(confirmations) < 0.60 or sum(confirmations) < 1.60:
            continue
        if best is None or separation > best[1]:
            best = float(cut), separation
    return best


def _select_near_layer(mask, depth, raw_depth, separation):
    x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
    roi = np.s_[y:y + height, x:x + width]
    original, z, r = mask[roi], depth[roi], raw_depth[roi]
    layers = _depth_layers(z, r, original, separation)
    if layers is None:
        return None
    cut, gap = layers
    valid = np.isfinite(z) & (z > 0.1)
    near = original & valid & (z < cut)
    area = int(np.count_nonzero(original))
    near_area = int(np.count_nonzero(near))
    clipped = x == 0 or y == 0 or x + width == mask.shape[1] or y + height == mask.shape[0]
    # Preserve compact silhouettes, and avoid replacing a whole visible object with a small foreground occluder.
    if (area >= 0.70 * width * height and near_area < 0.75 * area) or (not clipped and near_area < 0.25 * area):
        return None
    # Avoid selecting an isolated sliver or scattered depth errors as the foreground instance.
    counts = cv2.connectedComponentsWithStats(near.astype(np.uint8), connectivity=8)[2][1:, cv2.CC_STAT_AREA]
    if not len(counts) or counts.max() < max(180, 0.45 * near.sum()):
        return None
    selected = near | (original & ~valid & cv2.dilate(near.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    refined = np.zeros_like(mask)
    refined[roi] = selected
    return refined, {"depth_cut_m": cut, "separation_m": gap, "removed_pixels": int(np.count_nonzero(original & ~selected))}


def refine_masks(detections, masks, scores, *, rgb, depth, raw_depth, camera, limits, settings):
    audit = {"rejected_instances": [], "refined_masks": []}
    if not settings.enabled or not len(masks):
        return detections, masks, scores, audit
    xyz, valid = _sample_world(depth, camera, limits) if depth is not None and camera is not None else (None, None)
    lab = cv2.cvtColor(rgb[::4, ::4], cv2.COLOR_RGB2LAB) if xyz is not None else None
    retained, output_masks, indices = [], [], []
    for i, (box, mask) in enumerate(zip(detections, masks)):
        x0, y0, x1, y1 = box["xyxy"]
        box_fraction = (x1 - x0) * (y1 - y0) / mask.size
        area = int(np.count_nonzero(mask))
        mask_fraction = area / mask.size
        diag = {"proposal_id": box["proposal_id"], "detector_label": box["label"], "xyxy": box["xyxy"]}
        reason = _structural_label(box["label"], box_fraction, mask_fraction)
        if reason is None and xyz is not None and mask_fraction >= 0.010:
            reason = _structural_surface(mask[::4, ::4], xyz, valid, lab, mask_fraction, settings)
        if reason is not None:
            audit["rejected_instances"].append({**diag, "reason": reason})
            continue
        if depth is not None and raw_depth is not None and area >= 1600:
            isolated = _select_near_layer(mask, depth, raw_depth, settings.layer_separation_m)
            if isolated is not None:
                mask, detail = isolated
                x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
                box = {**box, "refined_xyxy": [x, y, x + width, y + height]}
                audit["refined_masks"].append({**diag, **detail})
        retained.append(box)
        output_masks.append(mask)
        indices.append(i)
    if len(retained) == len(detections) and not audit["refined_masks"]:
        return detections, masks, scores, audit
    output = np.stack(output_masks) if output_masks else masks[:0]
    return retained, output, scores[indices], audit


def check_large_boxes(instances, counts, settings):
    """Keep the cloud, but hide a large box whose extrema lack connected support."""
    suppressed = {}
    if not settings.enabled:
        return instances, suppressed
    kept = []
    for item in instances:
        box = item.box
        if box is None:
            kept.append(item)
            continue
        sizes = np.asarray(box.size_xyz_m)
        long_axis = int(sizes.argmax())
        is_large = sizes[long_axis] >= settings.large_box_m
        slender = sizes[long_axis] >= 0.65 and sizes[long_axis] >= 4 * np.partition(sizes, 1)[1]
        if not is_large and not slender:
            kept.append(item)
            continue
        support = len(item.xyz) / max(1, int(counts[item.instance_id]))
        coords = _box_coordinates(item.xyz, box.yaw_rad)
        limits = np.quantile(coords, [0.06, 0.94], axis=1)
        coverage = (limits[1] - limits[0]) / sizes
        large_axes = sizes >= 0.83 * settings.large_box_m
        weak_extent = bool(np.any(coverage[large_axes] < 0.47))
        inflated = np.count_nonzero(large_axes & (coverage < 0.40)) >= 2
        gap_axes = {i for i in (0, 1) if sizes[i] >= 1.5}
        if slender:
            gap_axes.add(long_axis)
        separated = any(_has_large_gap(coords[i], sizes[i]) for i in gap_axes)
        weak_geometry = is_large and (inflated or (support < 0.23 and len(item.xyz) < 1800)
                                      or (weak_extent and support < 0.72))
        if separated or weak_geometry:
            suppressed[item.instance_id] = {"reason": "disconnected_geometry" if separated else "weak_geometry",
                                            "point_support_fraction": support,
                                            "axis_core_fractions": coverage.tolist()}
            item = replace(item, box=None)
        kept.append(item)
    return kept, suppressed


def _has_large_gap(axis, size):
    # Require populated regions on both sides of a sizable empty interval.
    histogram, _ = np.histogram(axis, bins=16)
    prefix = np.cumsum(histogram)
    minimum = 0.12 * len(axis)
    gap = max(3, int(np.ceil(16 * 0.40 / size)))
    return any(prefix[start - 1] >= minimum and len(axis) - prefix[start + gap - 1] >= minimum
               and prefix[start + gap - 1] - prefix[start - 1] < max(3, 0.008 * len(axis))
               for start in range(1, len(histogram) - gap))
