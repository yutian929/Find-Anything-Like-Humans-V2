"""Estimate reliable pose and extent changes from measured surfaces."""

import numpy as np

from ..models import Box


_FOOTPRINT_ANGLES = np.deg2rad(np.arange(0, 90, 3))


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))


def split_depth_layers(surface, observer):
    """Detect two measured patches separated along a narrow line of sight."""
    if len(surface.xyz) < 16:
        return False
    xyz = surface.xyz - observer
    ray = xyz.mean(axis=0)
    distance = np.linalg.norm(ray)
    if distance < 1e-6:
        return False
    ray /= distance
    depth = xyz @ ray
    span = np.ptp(depth)
    if span < .80:
        return False
    # Wide objects may have an occluded center, even across a large depth gap.
    offset = xyz - depth[:, None] * ray
    if np.max(np.einsum("ij,ij->i", offset, offset)) > (span / 6.) ** 2:
        return False
    order = np.argsort(depth)
    gaps = np.diff(depth[order])
    cut = int(gaps.argmax()) + 1
    if gaps[cut - 1] < max(.60, .60 * span):
        return False
    # Count distinct measured voxels, not repeated pixels or repaired depth.
    measured = surface.measured[order]
    return min(measured[:cut].sum(), measured[cut:].sum()) >= max(4, .05 * len(depth))


def connected_horizontal_extent(xyz, measured, box):
    """Reject distinct measured surfaces or trim detached unsupported points."""
    major = int(np.argmax(box.size[:2]))
    span = box.size[major]
    if span < 0.90 or box.size[2] < 0.30 or len(xyz) < 40:
        return slice(None)
    along = (xyz - box.center) @ axes(box.yaw)[:, major]
    order = np.argsort(along)
    cuts = np.flatnonzero(np.diff(along[order]) >= max(0.16, 0.12 * span)) + 1
    if not len(cuts):
        return slice(None)

    sections = np.split(order, cuts)
    counts = np.array([np.count_nonzero(measured[rows]) for rows in sections])
    sizes = np.array([len(rows) for rows in sections])
    supported = np.flatnonzero(counts >= np.maximum(max(12, 0.10 * len(xyz)), 0.28 * sizes))
    # A broad view can legitimately have an occluded center. Only reject
    # separated measured sections as a joined mask in a narrow footprint.
    if len(supported) > 1 and span >= 3.2 * min(box.size[:2]):
        return None
    if len(supported) == 1:
        main = supported[0]
        if (sizes[main] >= 0.55 * len(xyz) and counts.sum() - counts[main] <=
                max(2, 0.06 * (len(xyz) - sizes[main]))):
            return np.sort(sections[main])
    return slice(None)


def covers_extent(box, points, fraction):
    """A view should reach both ends of each substantial axis before replacing it."""
    local = (points - box.center) @ axes(box.yaw)
    low, high = np.quantile(local, (0.02, 0.98), axis=0)
    substantial = box.size >= 0.12
    half = box.size[substantial] * (fraction / 2)
    return bool(np.all(low[substantial] <= -half) and np.all(high[substantial] >= half))


def footprint_yaw(points, box, voxel):
    """Suggest an upright box heading only for a noticeably tighter footprint."""
    if len(points) < 28 or max(box.size[:2]) < 4 * voxel:
        return None
    sample = points[np.linspace(0, len(points) - 1, min(len(points), 384), dtype=np.intp), :2]
    x, y = (sample - box.center[:2]).T
    angles = np.r_[box.yaw, _FOOTPRINT_ANGLES]
    c, s = np.cos(angles), np.sin(angles)
    lo = max(1, round(0.025 * len(sample)))
    hi = len(sample) - 1 - lo
    along = np.partition(x[:, None] * c + y[:, None] * s, (lo, hi), axis=0)
    across = np.partition(-x[:, None] * s + y[:, None] * c, (lo, hi), axis=0)
    area = np.maximum(along[hi] - along[lo], voxel) * np.maximum(across[hi] - across[lo], voxel)
    best = int(area.argmin())
    # The two horizontal axes are interchangeable. Choose the equivalent
    # angle closest to the existing heading and keep near-ties stable.
    turn = (angles[best] - box.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if area[best] <= 0.88 * area[0] and abs(turn) >= np.deg2rad(5):
        return float((box.yaw + turn + np.pi / 2) % np.pi - np.pi / 2)
    return None


def end_on_axes(box, camera):
    """Return substantial axes foreshortened along the viewing ray."""
    ray = box.center - camera
    direction = np.abs(ray @ axes(box.yaw)) / max(np.linalg.norm(ray), 1e-6)
    return (direction > 0.88) & (box.size >= max(0.16, 0.75 * box.size.max()))


def shortens_end_on_axis(box, points, camera):
    protected = end_on_axes(box, camera)
    if not protected.any():
        return False
    local = ((points - box.center) @ axes(box.yaw))[:, protected]
    low, high = np.quantile(local, (0.02, 0.98), axis=0)
    half = 0.45 * box.size[protected]
    return bool(np.any((low > -half) | (high < half)))


def union_extent(first, second, *, partial, cleared=None):
    """Preserve previously observed bounds except at edges cleared by depth."""
    rotation = axes(first.yaw)
    half = np.abs(rotation.T @ axes(second.yaw)) @ (0.5 * second.size)
    center = (second.center - first.center) @ rotation
    first_half = 0.5 * first.size
    second_low, second_high = center - half, center + half
    low = np.minimum(-first_half, second_low)
    high = np.maximum(first_half, second_high)
    if cleared is not None:
        local = (cleared - first.center) @ rotation
        near_low = (local < second_low - 0.016) & (local < -0.83 * first_half)
        near_high = (local > second_high + 0.016) & (local > 0.83 * first_half)
        low = np.where(near_low.sum(axis=0) >= 2, second_low, low)
        high = np.where(near_high.sum(axis=0) >= 2, second_high, high)
    return Box(first.center + ((low + high) / 2) @ rotation.T, high - low, first.yaw, partial)


def panel_normal(box, *, min_width=0.32, min_length=0.48, max_thickness_fraction=0.24, max_thickness=0.13):
    # A normal is identifiable if two tangential extents are resolved and
    # the third is thin. OBB axes may describe a shelf, lid or upright panel.
    normal, middle, major = np.argsort(box.size)
    thickness, width, length = box.size[[normal, middle, major]]
    if width < min_width or length < min_length or thickness > min(max_thickness, max_thickness_fraction * width):
        return None
    return axes(box.yaw)[:, normal]


def panel_alignment(reference, panel, current, observed):
    """Register parallel sheets along the observable normal, leaving clipped edges fixed."""
    normal = panel_normal(panel)
    direction = panel_normal(observed)
    if normal is None or direction is None or abs(normal @ direction) < 0.95:
        return None
    if len(current.xyz) < 24 or current.measured.mean() < 0.46:
        return None

    basis = axes(panel.yaw)[:, np.argsort(panel.size)]
    old = (reference.xyz - panel.center) @ basis
    new = (current.xyz[current.measured] - panel.center) @ basis
    old_low, old_high = np.quantile(old, (0.02, 0.98), axis=0)
    new_low, new_high = np.quantile(new, (0.02, 0.98), axis=0)
    shared = np.minimum(old_high, new_high) - np.maximum(old_low, new_low)
    smaller = np.minimum(old_high - old_low, new_high - new_low)
    displacement = (new_low[0] + new_high[0] - old_low[0] - old_high[0]) / 2
    if (abs(displacement) > 0.18 or new_high[0] - new_low[0] > 0.10
            or np.any(shared[1:] < 0.72 * smaller[1:])):
        return None
    offset = normal * displacement
    distances = reference.tree.query(current.xyz - offset, distance_upper_bound=0.060)[0]
    if np.mean(np.isfinite(distances)) < 0.62:
        return None
    return offset, distances


def extension_region(box, surface, margin):
    """Identify new measured points on a broad continuation of the observed surface."""
    local = (surface.xyz - box.center) @ axes(box.yaw)
    half = 0.5 * box.size
    selected = np.zeros(len(surface.xyz), dtype=bool)
    for axis in range(3):
        transverse = (np.arange(3) != axis) & (box.size >= 0.09)
        if not transverse.any():
            continue
        for sign in (-1, 1):
            outside = surface.measured & (sign * local[:, axis] > half[axis] + margin[axis])
            if np.count_nonzero(outside) < max(10, 0.10 * len(local)):
                continue
            low, high = np.quantile(local[outside], (0.05, 0.95), axis=0)
            if np.any((high - low)[transverse] >= 0.56 * box.size[transverse]):
                selected |= outside
    return selected


_CORNERS = np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def box_corners(box):
    local = _CORNERS * (box.size / 2)
    sine, cosine = np.sin(box.yaw), np.cos(box.yaw)
    local[:, :2] = local[:, :2] @ [[cosine, sine], [-sine, cosine]]
    return local + box.center
