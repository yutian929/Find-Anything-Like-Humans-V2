"""Estimate horizontal box axes from surfaces and edges inside the image."""

from functools import lru_cache
from math import pi

import cv2
import numpy as np


def _axis_consensus(vectors, weights, tolerance_deg, minimum_votes, minimum_fraction):
    if len(vectors) < minimum_votes:
        return None
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    # Reversing a surface normal or exchanging the two horizontal axes leaves the same box.
    degrees = np.degrees(angles)
    bins = np.rint(degrees).astype(np.int32) % 90
    histogram = np.bincount(bins, weights=weights, minlength=90)
    extended = np.concatenate((histogram[-tolerance_deg:], histogram, histogram[:tolerance_deg]))
    peak = np.argmax(np.convolve(extended, np.ones(2 * tolerance_deg + 1), mode="valid"))
    delta = (degrees - peak + 45) % 90 - 45
    inliers = np.abs(delta) <= tolerance_deg
    fraction = float(weights[inliers].sum() / weights.sum())
    if fraction < minimum_fraction or np.count_nonzero(inliers) < minimum_votes:
        return None
    phase = 4 * angles[inliers]
    weight = weights[inliers]
    yaw = np.arctan2(weight @ np.sin(phase), weight @ np.cos(phase)) / 4
    return float(yaw), fraction


@lru_cache(maxsize=16)
def _normal_sample_positions(shape, stride, guard):
    height, width = shape
    y, x = np.arange(height), np.arange(width)
    rows = (y % stride == 0) & (y >= guard) & (y < height - guard)
    cols = (x % stride == 0) & (x >= guard) & (x < width - guard)
    return (rows[:, None] & cols).ravel()


def _cross_rows(a, b):
    """Cross products for the fixed N x 3 geometry batches."""
    out = np.empty_like(a)
    ax, ay, az = a.T
    bx, by, bz = b.T
    out[:, 0] = ay * bz - az * by
    out[:, 1] = az * bx - ax * bz
    out[:, 2] = ax * by - ay * bx
    return out


def surface_axis(xyz, pixel_indices, row_image, camera_position, border):
    """Vote with locally planar, near-vertical patches sampled from the organized cloud."""
    width = row_image.shape[1]
    step = 2
    stride = 3 if len(pixel_indices) >= 1500 else 2
    eligible = _normal_sample_positions(row_image.shape, stride, max(step, border))
    pixels = pixel_indices[eligible[pixel_indices]]
    row_image = row_image.ravel()
    rows = np.stack([row_image[pixels + offset] for offset in (0, -step, step, -step * width, step * width)])
    rows = rows[:, np.all(rows >= 0, axis=0)]
    if rows.shape[1] < 8:
        return None
    center, left, right, top, bottom = xyz[rows]
    horizontal = right - left
    vertical = bottom - top
    normals = _cross_rows(horizontal, vertical)
    norm = np.linalg.norm(normals, axis=1)
    direction = normals / np.maximum(norm[:, None], 1e-9)
    ray = center - camera_position
    incidence = np.abs(np.sum(direction * ray, axis=1)) / np.maximum(np.linalg.norm(ray, axis=1), 1e-9)
    # A centered chord crossing a hole or a rounded transition often misses the center plane.
    across = np.abs(np.sum(((left + right) * 0.5 - center) * direction, axis=1))
    along = np.abs(np.sum(((top + bottom) * 0.5 - center) * direction, axis=1))
    residual = np.maximum(across, along)
    good = (norm > 1e-8) & (np.abs(direction[:, 2]) <= 0.52) & (incidence >= 0.24) & (residual <= 0.012)
    return _axis_consensus(direction[good, :2], incidence[good], 9, 8, 0.46)


def contour_axis(xyz, pixel_indices, row_image, ids, depth, border):
    """Use straight horizontal 3D edges with no evidence of image truncation or a nearer occluder."""
    height, width = row_image.shape
    y, x = np.divmod(pixel_indices, width)
    y0, x0 = y.min(), x.min()
    patch = (row_image[y0:y.max() + 1, x0:x.max() + 1] >= 0).astype(np.uint8)
    contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    vectors, weights = [], []
    instance_id = ids[y[0], x[0]]
    border = max(3, border)
    for contour in contours:
        if len(contour) < 18:
            continue
        line = contour[:, 0, :] + [x0, y0]
        middle = np.arange(0, len(line), 4)
        indices = (middle + np.array([-5, 0, 5])[:, None]) % len(line)
        x, y = line[indices].transpose(2, 0, 1)
        interior = ((x >= border) & (x < width - border) & (y >= border) & (y < height - border)).all(axis=0)
        x, y = x[:, interior], y[:, interior]
        if not x.shape[1]:
            continue
        dx, dy = x[2] - x[0], y[2] - y[0]
        scale = 3 / np.maximum(np.hypot(dx, dy), 1)
        offset_x = np.rint(-dy * scale).astype(np.int32)
        offset_y = np.rint(dx * scale).astype(np.int32)
        side_x = x[1] + np.stack((offset_x, -offset_x))
        side_y = y[1] + np.stack((offset_y, -offset_y))
        exterior = ids[side_y, side_x] != instance_id
        side_z = depth[side_y, side_x]
        z = depth[y[1], x[1]]
        # Avoid cutouts introduced by filtering and silhouettes formed by nearer occluders.
        occluded = exterior & (side_z > 0) & (side_z < z - (0.13 + 0.035 * z))
        visible = exterior.any(axis=0) & ~occluded.any(axis=0)
        a, m, b = xyz[row_image[y, x]][:, visible]
        edge = b - a
        length = np.linalg.norm(edge, axis=1)
        deviation = np.linalg.norm(_cross_rows(m - a, edge), axis=1) / np.maximum(length, 1e-9)
        good = (length >= 0.018) & (np.abs(edge[:, 2]) <= 0.22 * length) & (deviation <= 0.006 + 0.06 * length)
        vectors.append(edge[good, :2])
        weights.append(np.minimum(length[good], 0.15))
    if not vectors:
        return None
    return _axis_consensus(np.concatenate(vectors), np.concatenate(weights), 9, 5, 0.51)


def long_axis_yaw(xy):
    _, (width, height), angle = cv2.minAreaRect(np.ascontiguousarray(xy))
    return np.deg2rad(angle) + (pi / 2 if height > width else 0.0)
