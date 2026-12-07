"""Remove spatially isolated mask islands outside the supplied observation OBB.

Sampling discovers candidates; full-resolution voxel connectivity confirms each
candidate before editing. Connected extensions outside the box are retained.
"""
from dataclasses import dataclass
import time

import cv2
import numpy as np
from scipy.ndimage import label as label_volume
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from falhv2.map_maintainer.object_map.runtime_support.frame_geometry import FrameGeometry


_NEIGHBORS = np.asarray([
    (x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
    if (x, y, z) > (0, 0, 0)
], dtype=np.int64)
_STRUCTURE = np.ones((3, 3, 3), dtype=np.uint8)


@dataclass
class MaskRefinementResult:
    raw_masks: np.ndarray
    masks: np.ndarray
    removed_pixels: np.ndarray
    reasons: list[str]
    elapsed_ms: float

    @property
    def changed_indices(self):
        return np.flatnonzero(self.removed_pixels).astype(np.int32)

    @property
    def budget_skipped(self):
        return self.reasons.count("time_budget")


class SpatialMaskRefiner:
    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", False))
        for name, default in dict(voxel_size_m=.03, bbox_margin_m=.03,
                                  min_depth_m=.1, max_depth_m=7., budget_ms=8.).items():
            value = float(cfg.get(name, default))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"mask_refine.{name} must be finite and nonnegative")
            setattr(self, name, value)
        if self.voxel_size_m == 0 or not 0 < self.min_depth_m <= self.max_depth_m:
            raise ValueError("mask_refine has invalid voxel size or depth limits")
        for name, default in dict(point_stride=3, min_anchor_points=8,
                                  min_cluster_points=3, max_sampled_points=8192,
                                  max_full_points=30000, max_dense_cells=65536,
                                  max_sparse_voxels=4096).items():
            value = int(cfg.get(name, default))
            if value < 1:
                raise ValueError(f"mask_refine.{name} must be positive")
            setattr(self, name, value)

    def _labels(self, points):
        """26-neighbor occupied-voxel components, without an N-point radius graph."""
        # Three contiguous coordinate rows keep min/max reductions inexpensive.
        coords = np.floor(np.ascontiguousarray(points.T) / self.voxel_size_m).astype(np.int64)
        coords -= coords.min(axis=1)[:, None]
        dims = coords.max(axis=1) + 1
        cells = int(dims[0]) * int(dims[1]) * int(dims[2])
        if cells <= self.max_dense_cells:
            occupied = np.zeros(tuple(dims), dtype=np.uint8)
            occupied[tuple(coords)] = 1
            labels, count = label_volume(occupied, structure=_STRUCTURE)
            return count, labels[tuple(coords)] - 1
        # Padding makes linear-key neighbor offsets safe at volume boundaries.
        dims += 2
        if int(dims[0]) * int(dims[1]) * int(dims[2]) > np.iinfo(np.int64).max:
            return None
        weights = np.array([dims[1] * dims[2], dims[2], 1], dtype=np.int64)
        codes = weights @ (coords + 1)
        unique, inverse = np.unique(codes, return_inverse=True)
        if len(unique) > self.max_sparse_voxels:
            return None
        keys = unique[:, None] + (_NEIGHBORS @ weights)[None, :]
        targets = np.searchsorted(unique, keys)
        valid = targets < len(unique)
        valid &= unique[np.minimum(targets, len(unique) - 1)] == keys
        sources = np.broadcast_to(np.arange(len(unique))[:, None], keys.shape)[valid]
        graph = coo_matrix((np.ones(len(sources), dtype=np.uint8),
                            (sources, targets[valid])),
                           shape=(len(unique), len(unique))).tocsr()
        count, labels = connected_components(graph, directed=False)
        return count, labels[inverse]

    def _box(self, corners):
        if not np.isfinite(corners).all():
            return None
        edges = corners[[1, 3, 4]] - corners[0]
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1e-5):
            return None
        axes = edges / lengths[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=.05):
            return None
        return corners.mean(axis=0), axes, lengths * .5 + self.bbox_margin_m

    @staticmethod
    def _inside(points, box):
        center, axes, extent = box
        local = np.einsum("ij,kj->ik", points - center, axes, optimize=False)
        return (np.abs(local) <= extent).all(axis=1)

    def refine(self, raw_masks: np.ndarray, corners: np.ndarray, *,
               frame_geometry: FrameGeometry) -> MaskRefinementResult:
        started = time.perf_counter()
        raw = np.asarray(raw_masks, dtype=bool)
        corners = np.asarray(corners, dtype=np.float32)
        if raw.ndim != 3 or raw.shape[1:] != frame_geometry.depth_m.shape:
            raise ValueError("mask_refine masks must be [N,H,W] matching frame geometry")
        if corners.shape != (len(raw), 8, 3):
            raise ValueError("mask_refine corners must be [N,8,3] aligned with masks")
        # Keep the original SAM2 output alive and never modify it, even when off.
        output = raw.copy()
        removed = np.zeros(len(raw), dtype=np.int32)
        reasons = ["disabled" if not self.enabled else "no_spatial_islands"] * len(raw)
        deadline = started + self.budget_ms / 1000 if self.budget_ms else np.inf
        if self.enabled and len(raw):
            valid = frame_geometry.valid_depth(minimum=self.min_depth_m, maximum=self.max_depth_m)
            xyz = frame_geometry.camera
            stride = self.point_stride
            coarse_xyz, coarse_valid = xyz[::stride, ::stride], valid[::stride, ::stride]
            for index, mask in enumerate(raw):
                if time.perf_counter() >= deadline:
                    reasons[index:] = ["time_budget"] * (len(raw) - index)
                    break
                box = self._box(corners[index])
                if box is None:
                    reasons[index] = "invalid_bbox"
                    continue
                sampled = mask[::stride, ::stride] & coarse_valid
                points = coarse_xyz[sampled]
                if len(points) < self.min_anchor_points:
                    reasons[index] = "insufficient_box_support"
                    continue
                if len(points) > self.max_sampled_points:
                    reasons[index] = "sample_point_limit"
                    continue
                inside = self._inside(points, box)
                if inside.sum() < self.min_anchor_points:
                    reasons[index] = "insufficient_box_support"
                    continue
                if inside.all():
                    continue
                components = self._labels(points)
                if components is None:
                    reasons[index] = "voxel_limit"
                    continue
                count, labels = components
                anchors = np.bincount(labels[inside], minlength=count)
                if (anchors > 0).all():
                    continue
                if time.perf_counter() >= deadline:
                    reasons[index:] = ["time_budget"] * (len(raw) - index)
                    break
                # Sampling can miss a narrow connecting strip. Recheck all valid
                # mask pixels so that such a strip protects the entire extension.
                left, top, width, height = cv2.boundingRect(mask.view(np.uint8))
                roi = (slice(top, top + height), slice(left, left + width))
                full = mask[roi] & valid[roi]
                if np.count_nonzero(full) > self.max_full_points:
                    reasons[index] = "full_point_limit"
                    continue
                ys, xs = np.nonzero(full)
                points = xyz[roi][ys, xs]
                components = self._labels(points)
                if components is None:
                    reasons[index] = "voxel_limit"
                    continue
                count, labels = components
                inside = self._inside(points, box)
                anchors = np.bincount(labels[inside], minlength=count)
                sizes = np.bincount(labels, minlength=count)
                islands = (anchors == 0) & (sizes >= self.min_cluster_points)
                reject = islands[labels]
                # Time-limited objects are retained intact; publish edits only
                # after full-resolution connectivity has been confirmed.
                if time.perf_counter() >= deadline:
                    reasons[index:] = ["time_budget"] * (len(raw) - index)
                    break
                if reject.any():
                    output[index, top + ys[reject], left + xs[reject]] = False
                    removed[index] = np.count_nonzero(reject)
                    reasons[index] = "refined"
        return MaskRefinementResult(raw, output, removed, reasons,
                                    (time.perf_counter() - started) * 1000)
