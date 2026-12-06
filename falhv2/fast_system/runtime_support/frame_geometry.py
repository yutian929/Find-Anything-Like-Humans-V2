"""Owned, pixel-indexed geometry shared by the consumers of one RGB-D frame."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class FrameGeometry:
    depth_m: np.ndarray
    camera: np.ndarray
    world: np.ndarray
    valid: np.ndarray
    _valid_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_depth(cls, depth: np.ndarray, K: np.ndarray, T_map_camera: np.ndarray):
        height, width = depth.shape
        valid = np.isfinite(depth) & (depth > 0)
        camera = np.empty((height, width, 3), dtype=np.float32)
        # Keep pixel correspondence; invalid pixels have NaN XYZ. No consumer's
        # range/stride is imposed on the shared projection.
        camera[..., 0] = (np.arange(width)[None] - K[0, 2]) * depth / K[0, 0]
        camera[..., 1] = (np.arange(height)[:, None] - K[1, 2]) * depth / K[1, 1]
        camera[..., 2] = depth
        camera[~valid] = np.nan
        world = np.ascontiguousarray(camera @ T_map_camera[:3, :3].T, dtype=np.float32)
        world += T_map_camera[:3, 3]
        # Every call owns fresh XYZ arrays; never reuse them while the Rerun
        # worker may still be reading this frame.
        return cls(depth, camera, world, valid)

    def valid_depth(self, stride: int = 1, minimum: float = 0.0, maximum: float = np.inf):
        """Read-only range mask shared within this immutable frame geometry."""
        key = (stride, minimum, maximum)
        cached = self._valid_cache.get(key)
        if cached is not None:
            return cached
        z = self.depth_m[::stride, ::stride]
        result = self.valid[::stride, ::stride] & (z >= minimum) & (z <= maximum)
        result.setflags(write=False)
        self._valid_cache[key] = result
        return result

    def sample(self, mask: np.ndarray, stride: int = 1,
               minimum: float = 0.0, maximum: float = np.inf, *, world: bool = False,
               bounds: tuple[int, int, int, int] | None = None):
        """Sample in global stride order; bounds must enclose the mask support."""
        valid = self.valid_depth(stride, minimum, maximum)
        x0 = y0 = 0
        if bounds is None:
            selected = np.asarray(mask[::stride, ::stride], dtype=bool) & valid
        else:
            left, top, width, height = bounds
            # Align to the ORIGINAL image's stride grid, not the ROI's origin.
            x0, y0 = (left + stride - 1) // stride, (top + stride - 1) // stride
            x1 = (left + width + stride - 1) // stride
            y1 = (top + height + stride - 1) // stride
            selected = (np.asarray(mask[y0*stride:y1*stride:stride,
                                        x0*stride:x1*stride:stride], dtype=bool)
                        & valid[y0:y1, x0:x1])
        # One flat scan avoids NumPy's two-coordinate nonzero pass and keeps
        # exactly the same row-major point order, including strided masks.
        indices = np.flatnonzero(selected)
        ys, xs = np.divmod(indices, selected.shape[1])
        ys = (ys + y0) * stride
        xs = (xs + x0) * stride
        flat_points = (self.world if world else self.camera).reshape(-1, 3)
        points = flat_points[ys * self.depth_m.shape[1] + xs]
        return points, ys, xs
