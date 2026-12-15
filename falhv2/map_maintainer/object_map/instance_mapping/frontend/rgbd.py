"""Project color-aligned RGB-D into robot coordinates."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    target_from_camera: np.ndarray
    target_frame: str


@dataclass(frozen=True)
class Capture:
    bgr: np.ndarray
    stamp_ns: int | None
    camera: Camera | None = None
    raw_depth_m: np.ndarray | None = None


@dataclass(frozen=True)
class DepthCloud:
    depth_m: np.ndarray
    xyz: np.ndarray
    rgb: np.ndarray
    instance_ids: np.ndarray
    pixel_indices: np.ndarray
    valid_depth: np.ndarray


@lru_cache(maxsize=8)
def _inverse_intrinsics(values, dtype):
    return np.linalg.inv(np.asarray(values, dtype=dtype).reshape(3, 3))


def inverse_intrinsics(K):
    """Cache by matrix values so calibration updates take effect immediately."""
    return _inverse_intrinsics(tuple(K.flat), K.dtype)


def camera_rays(x, y, K):
    pixels = np.column_stack((x, y, np.ones(len(x))))
    return pixels @ inverse_intrinsics(K).T


def _world_points(depth, valid_pixels, camera):
    # Backprojection is affine in pixel coordinates at unit optical depth.
    # Project each axis separately to avoid building two H x W x 3 temporaries.
    width = depth.shape[1]
    rotation = camera.target_from_camera[:3, :3] @ inverse_intrinsics(camera.K)
    origin = camera.target_from_camera[:3, 3]
    xyz = np.empty((len(valid_pixels), 3), dtype=np.float32)
    if len(valid_pixels) < depth.size // 4:
        y, x = np.divmod(valid_pixels, width)
        z = depth.ravel()[valid_pixels]
        for axis, (a, b, c) in enumerate(rotation):
            xyz[:, axis] = (a * x + b * y + c) * z + origin[axis]
        return xyz

    # Dense frames benefit from separable rows and columns. Only one full
    # precision image is needed at a time, including for a depth image with holes.
    x = np.arange(width)
    y = np.arange(depth.shape[0])[:, None]
    complete = len(valid_pixels) == depth.size
    for axis, (a, b, c) in enumerate(rotation):
        component = (a * x + c) + b * y
        component *= depth
        component += origin[axis]
        xyz[:, axis] = component.ravel() if complete else component.ravel()[valid_pixels]
    return xyz


def project_depth(depth_m, rgb, ids, camera: Camera, limits_m, *, exclude=None) -> DepthCloud:
    """Use the same valid pixels to sample XYZ, RGB and instance IDs."""
    if depth_m.shape != ids.shape or depth_m.shape != rgb.shape[:2]:
        raise ValueError("Depth, RGB and mask dimensions must match")
    lo, hi = limits_m
    depth = depth_m.ravel()
    valid = np.isfinite(depth) & (depth >= lo) & (depth <= hi)
    if exclude is not None:
        # Exclude people from the scene cloud as well as the instance points.
        # Preserve the original depth for occlusion checks and the raw image panel.
        if exclude.shape != ids.shape or exclude.dtype != np.bool_:
            raise ValueError("Point exclusion requires a boolean mask aligned to the depth image")
    pixels = np.flatnonzero(valid if exclude is None else valid & ~exclude.ravel())
    xyz = _world_points(depth_m, pixels, camera)
    colors, labels = rgb.reshape(-1, 3), ids.ravel()
    if len(pixels) == depth.size:
        colors, labels = colors.copy(), labels.copy()
    else:
        colors, labels = colors[pixels], labels[pixels]
    return DepthCloud(depth_m, xyz, colors, labels, pixels, valid.reshape(depth_m.shape))
