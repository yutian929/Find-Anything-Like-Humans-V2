"""Bounded geometry checks for publishing unusually large object boxes."""

import numpy as np

from .shape import axes, box_corners


def large_box(box):
    x, y, z = box.size
    return max(x, y, z) >= 1.50 and (int(x >= 0.80) + int(y >= 0.80) + int(z >= 0.80)) >= 2


def weak_box_support(box, xyz):
    """Find corner-supported boxes and envelopes around multiple vertical surfaces."""
    if len(xyz) < 12 or box.size.min() < 0.50:
        return None
    points = xyz[::max(1, (len(xyz) + 511) // 512)]
    local = (points - box.center) @ axes(box.yaw)
    half = box.size / 2
    if np.mean((np.abs(local) >= 0.70 * half).all(axis=1)) >= 0.55:
        return "corner_supported"
    if min(box.size[:2]) < 1.40 or box.size[2] < 0.80:
        return None
    on_sides = np.zeros(len(points), dtype=bool)
    for axis in (0, 1):
        coordinate = local[:, axis]
        near_edge = np.abs(coordinate) >= half[axis] - min(0.24, 0.10 * box.size[axis])
        transverse = [1 - axis, 2]
        side = np.zeros(len(points), dtype=bool)
        for face in (near_edge & (coordinate < 0), near_edge & (coordinate >= 0)):
            if np.count_nonzero(face) < max(12, 0.12 * len(points)):
                continue
            patch = local[face][:, transverse]
            span = np.ptp(patch, axis=0)
            if np.any(span < (0.95, 0.70)):
                continue
            bins = np.minimum(((patch - patch.min(axis=0)) / span * 5).astype(int), 4)
            interior = ((bins > 0) & (bins < 4)).all(axis=1)
            if len(np.unique(bins[interior, 0] * 5 + bins[interior, 1])) >= 4:
                side |= face
        if not side.any():
            return None
        on_sides |= side
    return "multiple_vertical_surfaces" if np.mean(on_sides) >= 0.58 else None


def large_clear_volume(box, frame):
    """Test free space inside the OBB on at most 484 rays of original depth."""
    pose = frame.T_map_camera
    corners = (box_corners(box) - pose[:3, 3]) @ pose[:3, :3]
    if np.any(corners[:, 2] <= 0.08):
        return None
    pixels = corners @ frame.K[:2].T / corners[:, 2, None]
    height, width = frame.raw_depth.shape
    low = np.maximum(np.floor(pixels.min(axis=0)), 0).astype(int)
    high = np.minimum(np.ceil(pixels.max(axis=0)), (width - 1, height - 1)).astype(int)
    if np.any(high - low < 10):
        return None
    x, y = (np.unique(np.rint(np.linspace(a, b, 22)).astype(int)) for a, b in zip(low, high))
    x, y = (values.ravel() for values in np.meshgrid(x, y))
    camera_rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(frame.K).T
    rotation = axes(box.yaw)
    rays = camera_rays @ pose[:3, :3].T @ rotation
    rays = np.where(np.abs(rays) < 1e-10, 1e-10, rays)
    origin = (pose[:3, 3] - box.center) @ rotation
    half = box.size / 2
    a, b = (-half - origin) / rays, (half - origin) / rays
    enter = np.maximum(np.minimum(a, b).max(axis=1), 0)
    leave = np.maximum(a, b).min(axis=1)
    scale = np.linalg.norm(camera_rays, axis=1)
    length = (leave - enter) * scale
    crosses = length >= 0.50
    depth = frame.raw_depth[y, x]
    valid = crosses & np.isfinite(depth) & (depth > 0.1) & ((depth - enter) * scale >= -0.06)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask[y, x]
    count = np.count_nonzero(valid)
    if count < max(36, 0.45 * np.count_nonzero(crosses)):
        return None
    free = (np.minimum(depth, leave) - enter) * scale
    clear = valid & (free >= np.maximum(0.50, 0.72 * length))
    if np.count_nonzero(clear) >= 0.86 * count and np.median(free[valid]) >= 0.75:
        return True
    return False if np.count_nonzero(clear) <= 0.40 * count else None
