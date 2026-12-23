"""Bounded geometry checks for publishing unusually large object boxes."""

import numpy as np

from ..frontend.rgbd import camera_rays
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
    # A wall and floor can bound an empty room corner despite excellent
    # coverage on both planes. Require face interiors (not just frame rails).
    if min(box.size[:2]) >= .85 and max(box.size[:2]) >= 1.4 and box.size[2] >= .9:
        scaled = np.abs(local) / half
        base = (local[:, 2] < -half[2] + .16) & (scaled[:, :2] < .8).all(axis=1)
        wall = ((scaled[:, :2].max(axis=1) > .78) & (scaled[:, :2].min(axis=1) < .75)
                & (scaled[:, 2] < .75))
        if base.mean() > .08 and wall.mean() > .15 and (scaled < .60).all(axis=1).mean() < .06:
            return "floor_and_wall"
    if min(box.size[:2]) < .90 or box.size[2] < 0.80:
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
    if np.all(corners[:, 2] <= 0.08):
        return None
    height, width = frame.raw_depth.shape
    if np.any(corners[:, 2] <= .08):
        # A box crossing the camera plane cannot be bounded by projecting
        # its vertices. Sample the full image and let ray intersection clip it.
        low, high = np.array([0, 0]), np.array([width - 1, height - 1])
    else:
        pixels = corners @ frame.K[:2].T / corners[:, 2, None]
        low = np.maximum(np.floor(pixels.min(axis=0)), 0).astype(int)
        high = np.minimum(np.ceil(pixels.max(axis=0)), (width - 1, height - 1)).astype(int)
    if np.any(high - low < 10):
        return None
    x, y = (np.unique(np.rint(np.linspace(a, b, 22)).astype(int)) for a, b in zip(low, high))
    x, y = (values.ravel() for values in np.meshgrid(x, y))
    directions = camera_rays(x, y, frame.K)
    rotation = axes(box.yaw)
    rays = directions @ pose[:3, :3].T @ rotation
    rays = np.where(np.abs(rays) < 1e-10, 1e-10, rays)
    origin = (pose[:3, 3] - box.center) @ rotation
    half = box.size / 2
    a, b = (-half - origin) / rays, (half - origin) / rays
    enter = np.maximum(np.minimum(a, b).max(axis=1), 0)
    leave = np.maximum(a, b).min(axis=1)
    scale = np.linalg.norm(directions, axis=1)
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
