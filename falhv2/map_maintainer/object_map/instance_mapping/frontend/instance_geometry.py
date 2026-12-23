"""Suppress depth-edge artifacts and fit upright boxes to visible instance points."""

from dataclasses import dataclass
from math import atan2, cos, pi, sin

import cv2
import numpy as np

from .instance_orientation import instance_axes, long_axis_yaw
from .rgbd import Camera, DepthCloud


@dataclass(frozen=True)
class GeometrySettings:
    edge_radius_px: int = 2
    depth_jump_m: float = 0.12
    neighbor_tolerance_m: float = 0.025
    min_component_pixels: int = 8
    tail_quantile: float = 0.01
    tail_margin_m: float = 0.05
    min_box_points: int = 12
    occlusion_radius_px: int = 5
    grazing_slope: float = 3.6
    orientation_border_px: int = 6

    def __post_init__(self):
        for name in ("edge_radius_px", "min_component_pixels", "min_box_points", "occlusion_radius_px",
                     "orientation_border_px"):
            value = getattr(self, name)
            minimum = 0 if name == "edge_radius_px" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"instance_geometry.{name} must be an integer >= {minimum}")
        for name in ("depth_jump_m", "neighbor_tolerance_m", "tail_margin_m", "grazing_slope"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"instance_geometry.{name} must be finite and positive")
        if not 0 <= self.tail_quantile <= 0.1:
            raise ValueError("instance_geometry.tail_quantile must be between 0 and 0.1")


@dataclass(frozen=True)
class UprightBox:
    center_xyz_m: tuple[float, float, float]
    size_xyz_m: tuple[float, float, float]
    yaw_rad: float
    orientation_source: str
    orientation_support: float | None


@dataclass(frozen=True)
class CleanInstance:
    instance_id: int
    xyz: np.ndarray
    box: UprightBox | None
    truncated_image_edges: tuple[str, ...]
    bbox_suppression: dict | None = None


# Compare four undirected pairs to count all eight neighbours.
_ADJACENT = (
    (np.s_[:-1, :], np.s_[1:, :]),
    (np.s_[:, :-1], np.s_[:, 1:]),
    (np.s_[:-1, :-1], np.s_[1:, 1:]),
    (np.s_[:-1, 1:], np.s_[1:, :-1]),
)


def _supported_pixels(depth, ids, valid, settings):
    depth = np.where(valid, depth, 0).astype(np.float32, copy=False)
    tolerance = settings.neighbor_tolerance_m + 0.005 * depth
    supported = np.zeros(ids.shape, dtype=np.uint8)
    for a, b in _ADJACENT:
        same = (ids[a] == ids[b]) & valid[a] & valid[b]
        close = same & (np.abs(depth[a] - depth[b]) <= np.minimum(tolerance[a], tolerance[b]))
        supported[a] += close
        supported[b] += close
    keep = (ids > 0) & (supported >= 2)

    if settings.edge_radius_px:
        diameter = 2 * settings.edge_radius_px + 1
        kernel = np.ones((diameter, diameter), dtype=np.uint8)
        near_boundary = cv2.erode(ids, kernel) != cv2.dilate(ids, kernel)
        near_depth = cv2.erode(np.where(valid, depth, np.finfo(np.float32).max), kernel)
        far_depth = cv2.dilate(depth, kernel)
        depth_edge = (far_depth - near_depth) > settings.depth_jump_m + 0.015 * depth
        # Require more same-instance support where depth jumps at a mask boundary.
        keep &= ~(near_boundary & depth_edge & (supported < 3))
    return keep


def _remove_small_components(y, x, minimum):
    y, x = y - y.min(), x - x.min()
    mask = np.zeros((y.max() + 1, x.max() + 1), dtype=np.uint8)
    offsets = y * mask.shape[1] + x
    mask.ravel()[offsets] = 1
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    if count == 2:
        return None  # Only one foreground component, always kept.
    pixel_labels = labels.ravel()[offsets]
    areas = np.bincount(pixel_labels, minlength=count)
    return areas[pixel_labels] >= min(minimum, areas.max())


def _range_slope(depth, ids, K):
    valid = (ids != 0) & (depth > 0)
    components = []
    for (a, b), focal in zip((_ADJACENT[1], _ADJACENT[0]), (K[0, 0], K[1, 1])):
        same = valid[a] & valid[b] & (ids[a] == ids[b])
        difference = np.where(same, depth[b] - depth[a], 0)
        derivative = np.zeros_like(depth)
        derivative[a] = difference
        derivative[b] += difference
        count = np.zeros(ids.shape, dtype=np.uint8)
        count[a] = same
        count[b] += same
        np.maximum(count, 1, out=count)
        derivative *= np.float32(focal)
        derivative /= count
        components.append(derivative)
    horizontal, vertical = components
    np.hypot(horizontal, vertical, out=horizontal)
    horizontal /= np.maximum(depth, 0.1)
    return horizontal


def _occlusion_maps(depth, ids, valid, camera, raw, settings):
    working = np.where(valid, depth, 0).astype(np.float32, copy=False)
    size = 2 * settings.occlusion_radius_px + 1
    kernel = np.ones((size, size), dtype=np.uint8)
    nearer = cv2.erode(np.where(valid, working, np.finfo(np.float32).max), kernel)
    farther = cv2.dilate(working, kernel)
    boundary = cv2.erode(ids, kernel) != cv2.dilate(ids, kernel)
    discontinuity = (farther - nearer) > settings.depth_jump_m + 0.020 * working
    if raw is depth:
        # The two slopes cannot disagree when the organized cloud uses
        # the same measurement. No need to differentiate two full images.
        return boundary.ravel(), discontinuity.ravel(), None, working.ravel(), None
    slope = _range_slope(working, ids, camera.K)
    if raw is None:
        raw = np.zeros_like(working)
    else:
        raw = np.where(np.isfinite(raw) & (raw > 0), raw, 0).astype(np.float32, copy=False)
    return boundary.ravel(), discontinuity.ravel(), slope.ravel(), raw.ravel(), _range_slope(raw, ids, camera.K).ravel()


def _keep_occlusion_support(depth, raw, slope, raw_slope, boundary, discontinuity, angular_span, settings):
    raw_present = raw > 0
    reliable = raw_present & (raw_slope < 2.4)
    delta = depth - raw
    anchors = delta[reliable & (slope < 2.4) & (np.abs(delta) < 0.30 + 0.025 * depth)]
    bias = np.median(anchors) if len(anchors) >= 8 else 0.0
    error = np.abs(delta - bias)
    agrees = raw_present & (error < 0.05 + 0.021 * depth)
    risk = discontinuity & (boundary | (slope > 5))
    curtain = risk & (slope > settings.grazing_slope) & ~agrees
    contradicted = risk & reliable & (slope > 1.7) & (error > 0.085 + 0.025 * depth)
    keep = ~(curtain | contradicted)
    return _tail_support(depth, (boundary & discontinuity) | (raw_present & ~agrees), angular_span, keep)


def _linear_quantiles(values, fractions):
    """Linear quantiles along the last axis of finite, nonempty sensor samples."""
    positions = np.asarray(fractions) * (values.shape[-1] - 1)
    left = positions.astype(np.intp)
    right = np.minimum(left + 1, values.shape[-1] - 1)
    selected = np.partition(values, np.concatenate((left, right)), axis=-1)
    a, b = selected[..., left], selected[..., right]
    weight = positions - left
    # Interpolate from the nearer endpoint, matching numpy's rounding.
    delta = b - a
    return np.where(weight < .5, a + weight * delta, b - (1 - weight) * delta).T


def _tail_support(depth, risk, angular_span, keep=None):
    supported_depth = depth if keep is None else depth[keep]
    if keep is None:
        keep = np.ones(len(depth), dtype=bool)
    if len(supported_depth) >= 25:
        lo, median, hi = _linear_quantiles(supported_depth, (0.2, 0.5, 0.8))
        spread = hi - lo
        compact = angular_span * median < 0.24 and spread < 0.15
        margin = (max(0.025 + 0.012 * median, 0.62 * spread) if compact
                  else max(0.060 + 0.019 * median, 0.8 * spread))
        tail = (depth < lo - margin) | (depth > hi + margin)
        keep &= ~(tail & (risk | compact))
    return keep


def _box_coordinates(xyz, yaw):
    c, s = cos(yaw), sin(yaw)
    x, y, z = xyz.T
    return np.stack((c * x + s * y, -s * x + c * y, z))


def _principal_yaw(xyz):
    x, y = xyz[:, :2].T
    x, y = x - x.mean(), y - y.mean()
    return 0.5 * atan2(2 * np.sum(x * y), np.sum(x * x - y * y))


def _trim_tails(xyz, settings):
    q = settings.tail_quantile
    if not q or len(xyz) * q < 1:
        return np.ones(len(xyz), dtype=bool)
    local = _box_coordinates(xyz, _principal_yaw(xyz))
    lower, upper = _linear_quantiles(local, (q, 1 - q))
    margin = np.maximum(settings.tail_margin_m, 0.05 * (upper - lower))
    inliers = np.all((local >= (lower - margin)[:, None]) & (local <= (upper + margin)[:, None]), axis=0)
    return inliers if np.count_nonzero(inliers) >= settings.min_box_points else np.ones(len(xyz), dtype=bool)


def _dominant_depth_layer(depth):
    """Discard detached side layers before voxel sampling amplifies sparse returns."""
    n = len(depth)
    if n < 13 or np.ptp(depth) < .20:
        return None
    ordered = np.sort(depth)
    median = ordered[n // 2]
    # Search from the populated core outwards. Permit a few intermediate
    # samples to bridge a gap (stereo speckles or interpolated mask edges).
    # Do not crop tilted faces with continuous depth, or choose arbitrarily
    # between two substantial layers on an articulated or partly hidden object.
    step = 1 + n // 125  # allow at most 0.8% support across the gap
    margin = int(.20 * n) if n >= 64 else int(.08 * n)
    gap = max(.40, .065 * median) if n < 64 else .15 + .025 * median
    if step > 1:
        gap *= 1.35

    def tail_length(edge):
        gaps = np.abs(edge[step:] - edge[:-step])
        splits = np.flatnonzero(gaps >= gap)
        return int(splits[-1]) + step if len(splits) else 0

    near = tail_length(ordered[:margin + 1])
    far = tail_length(ordered[-margin - 1:][::-1])
    if not 0 < near + far <= .28 * n:
        return None
    # The sliding interval can overlap the edge of the main surface.
    # Retain its close neighbours rather than clipping a fixed percentile.
    guard = .20 * gap
    return (depth >= ordered[near] - guard) & (depth <= ordered[n - far - 1] + guard)


def _fit_box(xyz, yaw, source, support):
    local = _box_coordinates(xyz.astype(np.float64), yaw)
    lo, hi = local.min(axis=1), local.max(axis=1)
    x, y, z = (lo + hi) / 2
    c, s = cos(yaw), sin(yaw)
    center = (float(c * x - s * y), float(s * x + c * y), float(z))
    # Give planar and linear observations a thin, renderable box.
    length, width, height = (float(value) for value in np.maximum(hi - lo, 0.005))
    if width > length:
        length, width = width, length
        yaw += pi / 2
    yaw = (yaw + pi / 2) % pi - pi / 2
    return UprightBox(center, (length, width, height), yaw, source, support)


def _fit_visible_box(cloud, group, xyz, depth, axis, ids, camera, truncated, supported_count, settings):
    if len(group) < settings.min_box_points:
        return None
    pixels = cloud.pixel_indices[group]
    if axis is not None:
        yaw, support, source = axis
        return _fit_box(xyz, yaw, source, support)

    if not truncated:
        return _fit_box(xyz, long_axis_yaw(xyz[:, :2]), "footprint", None)
    if len(xyz) < max(24, 0.45 * supported_count) or np.ptp(depth) > 0.60:
        return None

    # Cropped rods and tripod legs can have too few planar pixels for a surface vote.
    # Fit their visible footprint only when the depth and shape support a slender object.
    box = _fit_box(xyz, long_axis_yaw(xyz[:, :2]), "slender_footprint", None)
    _, middle, longest = sorted(box.size_xyz_m)
    if longest < 2.4 * middle or np.ptp(depth) > 0.22 + 0.27 * longest:
        return None
    y, x = np.divmod(pixels, ids.shape[1])
    rays = np.column_stack((x / camera.K[0, 0], y / camera.K[1, 1])).astype(np.float32)
    _, sides, _ = cv2.minAreaRect(rays)
    short, long = sorted(sides)
    return box if long >= 2.7 * short else None


def _fit_measured_partial_box(xyz, depth, sensor):
    """Fit the visible footprint of a clipped object from a connected measured surface."""
    agrees = np.isfinite(sensor) & (sensor > 0.10) & (np.abs(depth - sensor) <= 0.05 + 0.018 * depth)
    count = np.count_nonzero(agrees)
    if count < max(64, 0.68 * len(xyz)):
        return None

    measured = xyz[agrees]
    stride = max(1, (len(measured) + 2047) // 2048)
    yaw = long_axis_yaw(measured[::stride, :2])
    xy = _box_coordinates(measured, yaw)[:2].T
    lower, upper = np.quantile(xy, (0.01, 0.99), axis=0)
    inside = ((xy >= lower) & (xy <= upper)).all(axis=1)
    points = measured[inside]
    # Limit the grid size at room scale. Repeated local samples, rather
    # than isolated points or diagonal bridges, support a footprint cell.
    voxel = max(0.045, float((upper - lower).max()) / 32)
    grid = np.floor((xy[inside] - lower) / voxel).astype(np.int32)
    cols, rows = grid.T
    width, height = grid.max(axis=0) + 1
    if min(width, height) < 4:
        return None
    hits = np.bincount(rows * width + cols, minlength=height * width).reshape(height, width)
    occupied = hits >= 3
    _, labels, stats, _ = cv2.connectedComponentsWithStats(occupied.astype(np.uint8), connectivity=4)
    if len(stats) < 2:
        return None
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == main
    area = int(stats[main, cv2.CC_STAT_AREA])
    if area < max(12, 0.72 * np.count_nonzero(occupied), 0.48 * width * height):
        return None
    supported = points[component[rows, cols]]
    if len(supported) < 0.65 * count:
        return None
    return _fit_box(supported, yaw, "measured_partial_footprint", area / (width * height)), supported


def _depth_support_conflict(depth, raw, pixels, width, camera, limits):
    """Check whether a broad instance has surface support in both depth images."""
    if len(depth) < 1200 or np.ptp(depth) < 0.55:
        return None
    y, x = np.divmod(pixels, width)
    x, y = x - x.min(), y - y.min()
    span_x, span_y = x.max(), y.max()
    reference = np.median(depth[::8])
    short, long = sorted((span_x * reference / camera.K[0, 0], span_y * reference / camera.K[1, 1]))
    if short < 0.32 or long < 0.85:
        return None

    # Sample the surviving mask pixels across a 3x3 grid in image coordinates.
    sample = (x % 3 == 0) & (y % 3 == 0)
    sensor = raw[pixels[sample]]
    paired = (sensor >= limits[0]) & (sensor <= limits[1])
    count = np.count_nonzero(paired)
    sampled = len(sensor)
    if count < max(100, 0.50 * sampled):
        return None

    regions = (3 * (3 * y[sample] // (span_y + 1)) + 3 * x[sample] // (span_x + 1))[paired]
    observed = np.bincount(regions, minlength=9)
    sensor = sensor[paired]
    difference = np.abs(depth[sample][paired] - sensor)
    conflict = difference > 0.16 + 0.044 * sensor
    fraction = np.count_nonzero(conflict) / count
    if fraction < 0.39:
        return None

    usable = observed >= max(12, 0.035 * count)
    usable_count = int(np.count_nonzero(usable))
    conflicts = np.bincount(regions[conflict], minlength=9)
    conflict_count = int(np.count_nonzero(usable & (conflicts >= 0.44 * observed)))
    if usable_count < 3 or conflict_count < max(2, 0.40 * usable_count):
        return None

    agrees = difference <= 0.08 + 0.025 * sensor
    support = np.bincount(regions[agrees], minlength=9)
    supported_count = int(np.count_nonzero(usable & (support >= 0.50 * observed)))
    if supported_count >= 0.60 * usable_count:
        return None

    return {"reason": "depth_source_conflict", "paired_depth_fraction": count / sampled,
            "depth_conflict_fraction": fraction, "comparable_regions": usable_count,
            "conflicting_regions": conflict_count, "supported_regions": supported_count}


def _image_truncations(ids):
    count = int(ids.max()) + 1
    return {name: np.bincount(side.ravel(), minlength=count) >= 3 for name, side in (
        ("left", ids[:, :2]), ("right", ids[:, -2:]), ("top", ids[:2, :]), ("bottom", ids[-2:, :]),
    )}


def clean_instances(cloud: DepthCloud, ids: np.ndarray, settings: GeometrySettings, *, camera: Camera,
                    raw_depth_m: np.ndarray | None = None,
                    depth_agreement_limits: tuple[float, float] | None = None,
                    support_mask: np.ndarray | None = None) -> list[CleanInstance]:
    """Filter on the image grid and reuse the projected XYZ of the surviving pixels."""
    # People may occlude a nearby object even though their own XYZ is excluded.
    valid = cloud.valid_depth
    keep = support_mask if support_mask is not None else _supported_pixels(cloud.depth_m, ids, valid, settings)
    rows = np.flatnonzero(keep.ravel()[cloud.pixel_indices])
    if not rows.size:
        return []
    rows = rows[np.argsort(cloud.instance_ids[rows], kind="stable")]
    splits = np.flatnonzero(np.diff(cloud.instance_ids[rows])) + 1
    boundary, discontinuity, slope, raw, raw_slope = _occlusion_maps(
        cloud.depth_m, ids, valid, camera, raw_depth_m, settings,
    )
    depth = cloud.depth_m.ravel()
    width = ids.shape[1]
    prepared = []
    groups = {}
    cut = _image_truncations(ids)
    instances = []
    for group in np.split(rows, splits):
        supported_count = len(group)
        instance_id = int(cloud.instance_ids[group[0]])
        truncated = tuple(name for name, touched in cut.items() if touched[instance_id])
        pixels = cloud.pixel_indices[group]
        y, x = np.divmod(pixels, width)
        angular_span = max(np.ptp(x) / camera.K[0, 0], np.ptp(y) / camera.K[1, 1])
        if slope is None:
            # All retained pixels have valid positive raw depth. With zero
            # discrepancy only the final depth tail check can reject a pixel.
            supported = _tail_support(depth[pixels], boundary[pixels] & discontinuity[pixels], angular_span)
        else:
            supported = _keep_occlusion_support(depth[pixels], raw[pixels], slope[pixels], raw_slope[pixels],
                                                boundary[pixels], discontinuity[pixels], angular_span, settings)
        if not supported.all():
            group = group[supported]
            if not len(group):
                continue
            y, x = y[supported], x[supported]
        connected = _remove_small_components(y, x, settings.min_component_pixels)
        if connected is not None:
            group = group[connected]
        xyz = cloud.xyz[group]
        tail_keep = _trim_tails(xyz, settings)
        if not tail_keep.all():
            group, xyz = group[tail_keep], xyz[tail_keep]
        group_depth = depth[cloud.pixel_indices[group]]
        main_layer = _dominant_depth_layer(group_depth)
        if main_layer is not None:
            group, xyz, group_depth = group[main_layer], xyz[main_layer], group_depth[main_layer]
        suppression = None
        if depth_agreement_limits is not None and raw_depth_m is not None:
            pixels = cloud.pixel_indices[group]
            suppression = _depth_support_conflict(group_depth, raw, pixels, width, camera,
                                                  depth_agreement_limits)
        prepared.append((instance_id, group, xyz, group_depth, truncated, supported_count, suppression))
        if suppression is None and len(group) >= settings.min_box_points:
            groups[instance_id] = group
    axes = instance_axes(cloud, groups, ids, camera, settings.orientation_border_px)
    for instance_id, group, xyz, group_depth, truncated, supported_count, suppression in prepared:
        box = None
        if suppression is None:
            box = _fit_visible_box(cloud, group, xyz, group_depth, axes.get(instance_id), ids, camera, truncated,
                                   supported_count, settings)
            if box is None and truncated and raw_depth_m is not None:
                measured_fit = _fit_measured_partial_box(xyz, group_depth, raw[cloud.pixel_indices[group]])
                if measured_fit is not None:
                    box, xyz = measured_fit
        instances.append(CleanInstance(instance_id, xyz, box, truncated, suppression))
    return instances
