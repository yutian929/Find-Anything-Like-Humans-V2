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


@lru_cache(maxsize=4)
def _pixel_rays(shape, intrinsics, dtype):
    y, x = np.indices(shape, dtype=np.float64)
    homogeneous = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    inverse = np.linalg.inv(np.asarray(intrinsics, dtype=dtype).reshape(3, 3))
    return homogeneous @ inverse.T


def project_depth(depth_m, rgb, ids, camera: Camera, limits_m) -> DepthCloud:
    """Use the same valid pixels to sample XYZ, RGB and instance IDs."""
    if depth_m.shape != ids.shape or depth_m.shape != rgb.shape[:2]:
        raise ValueError("Depth, RGB and mask dimensions must match")
    lo, hi = limits_m
    depth = depth_m.ravel()
    valid = np.isfinite(depth) & (depth >= lo) & (depth <= hi)
    pixel_indices = np.flatnonzero(valid)
    rays = _pixel_rays(depth_m.shape, tuple(camera.K.flat), camera.K.dtype)
    colors, instance_ids = rgb.reshape(-1, 3), ids.ravel()
    if len(pixel_indices) != depth.size:
        rays, depth = rays[pixel_indices], depth[pixel_indices]
        colors, instance_ids = colors[pixel_indices], instance_ids[pixel_indices]
    else:
        colors, instance_ids = colors.copy(), instance_ids.copy()
    camera_xyz = rays * depth[:, None]
    pose = camera.target_from_camera
    # Each point is a three-term dot product. Keep the work linear in the
    # point count without dispatching a tall, narrow matrix to threaded BLAS.
    xyz = np.einsum("ij,kj->ik", camera_xyz, pose[:3, :3])
    xyz += pose[:3, 3]
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    return DepthCloud(depth_m, xyz, colors, instance_ids, pixel_indices)
