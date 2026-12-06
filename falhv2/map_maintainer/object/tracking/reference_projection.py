"""Frame-local historical projections, with compact cached Z-buffer results."""
from dataclasses import dataclass
import weakref

import numpy as np


@dataclass
class ReferenceProjection:
    projected_pixels: np.ndarray
    depths: np.ndarray
    point_indices: np.ndarray
    pixels: np.ndarray
    expected: np.ndarray


class FrameReferenceProjector:
    def __init__(self):
        self.clear()

    def clear(self):
        self._frame = None
        self._signature = None
        self._cache = {}

    def project(self, frame, reference, near_plane, image_hw, *, require_finite=False):
        signature = (tuple(image_hw), frame.K.dtype.str, frame.K.tobytes(),
                     frame.T_map_camera.dtype.str, frame.T_map_camera.tobytes())
        if self._frame is not frame or self._signature != signature:
            self.clear()
            self._frame, self._signature = frame, signature
        points = reference.points_world
        key = (id(reference), id(points), near_plane, require_finite)
        entry = self._cache.get(key)
        if entry is not None and entry[0]() is reference and entry[1]() is points:
            return entry[2]
        camera = (points-frame.T_map_camera[:3, 3]) @ frame.T_map_camera[:3, :3]
        finite = np.isfinite(camera).all(axis=1)
        all_finite = bool(finite.all())
        keep = camera[:, 2] > near_plane
        if require_finite:
            keep &= finite
        indices = np.flatnonzero(keep)
        if not keep.all():
            camera = camera[keep]
        uv = camera @ frame.K.T
        uv = np.rint(uv[:, :2]/uv[:, 2:3]).astype(np.int64)
        h, w = image_hw
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if not inside.all():
            uv, camera, indices = uv[inside], camera[inside], indices[inside]
        projected = uv[:, 1]*w+uv[:, 0]
        zbuffer = np.full(h*w, np.inf, dtype=camera.dtype)
        np.minimum.at(zbuffer, projected, camera[:, 2])
        pixels = np.flatnonzero(np.isfinite(zbuffer))
        result = ReferenceProjection(projected, camera[:, 2].copy(), indices, pixels, zbuffer[pixels])
        entry = (weakref.ref(reference), weakref.ref(points), result)
        self._cache[key] = entry
        # Preserve the two callers' different handling of non-finite camera
        # points. Their projections are interchangeable only when all are finite.
        if all_finite:
            self._cache[(id(reference), id(points), near_plane, not require_finite)] = entry
        return result
