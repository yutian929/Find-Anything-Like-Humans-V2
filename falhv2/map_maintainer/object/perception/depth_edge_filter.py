"""NumPy/OpenCV port of DFKI's depth_filter core for metre depth images.

Source: https://github.com/DFKI-NI/astra_depth_filters/blob/
67e11cf61dd5ab83b30b1a5864473ee4cb427cba/src/depth_filter.cpp
Copyright (c) 2021, DFKI GmbH. BSD-3-Clause; see LICENSE.astra_depth_filters.

Keep the original signed (positive-only) Laplacian threshold, rectangular
dilation, strict depth-distance comparison and strict similar-count threshold.
The Laplacian uses ksize=1 and similarity always uses the eight 3x3 neighbours.
Adaptations: parameters use metres, invalid values become zero, invalid
neighbours cannot support valid pixels, and the outer image border is retained
because it has no full neighbourhood (upstream deletes edge candidates there).
This operates on refined depth only; it is not a Raw-Guided strategy.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DepthEdgeFilterResult:
    depth_m: np.ndarray
    candidate_count: int
    removed_count: int
    valid_ratio_before: float
    valid_ratio_after: float


@dataclass(frozen=True)
class DepthEdgeAnalysis:
    original: np.ndarray
    valid: np.ndarray
    edges: np.ndarray
    unsupported: np.ndarray
    working: np.ndarray


class DFKIDepthEdgeFilter:
    def __init__(self, cfg: dict):
        self.filter_threshold_m = float(cfg.get("filter_threshold_m", 0.5))
        self.dist_thresh_m = float(cfg.get("dist_thresh_m", 0.02))
        self.dilate_struct_size = self._integer(cfg, "dilate_struct_size", 3, 1, 9)
        # Upstream defaults to 3 (requires >=4 neighbours). Require >=2 by
        # default so a one-pixel-wide continuous line can survive.
        self.similar_thresh = self._integer(cfg, "similar_thresh", 1, 0, 8)
        if not np.isfinite(self.filter_threshold_m) or self.filter_threshold_m < 0:
            raise ValueError("depth_edge_filter.filter_threshold_m must be finite and >= 0")
        if not np.isfinite(self.dist_thresh_m) or self.dist_thresh_m <= 0:
            raise ValueError("depth_edge_filter.dist_thresh_m must be finite and > 0")
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.dilate_struct_size, self.dilate_struct_size)
        )

    @staticmethod
    def _integer(cfg: dict, name: str, default: int, minimum: int, maximum: int) -> int:
        value = cfg.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"depth_edge_filter.{name} must be an integer in [{minimum}, {maximum}]")
        return value

    def analyze(self, depth_m: np.ndarray) -> DepthEdgeAnalysis:
        if depth_m.ndim != 2 or not depth_m.size:
            raise ValueError(f"Expected nonempty HxW depth, got {depth_m.shape}")
        if not np.issubdtype(depth_m.dtype, np.floating):
            raise TypeError("depth_edge_filter expects floating-point depth in metres")
        valid = np.isfinite(depth_m) & (depth_m > 0)
        # Only this working image is used for detection; surviving output values
        # are copied verbatim, without smoothing, rescaling or hole filling.
        working = np.ascontiguousarray(np.where(valid, depth_m, 0), dtype=np.float32)
        laplacian = cv2.Laplacian(working, cv2.CV_32F, ksize=1)
        edges = (laplacian > self.filter_threshold_m).astype(np.uint8)

        similar = np.zeros(working.shape, dtype=np.uint8)
        # A pair has the same absolute depth difference in either direction.
        # Count both neighbours from four comparisons instead of eight, while
        # retaining the original per-neighbour validity and strict threshold.
        for a, b in (
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
            ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))),
        ):
            close = np.abs(working[a] - working[b]) < self.dist_thresh_m
            similar[a] += close & valid[b]
            similar[b] += close & valid[a]

        unsupported = np.zeros(working.shape, bool)
        unsupported[1:-1, 1:-1] = similar[1:-1, 1:-1] <= self.similar_thresh
        return DepthEdgeAnalysis(depth_m, valid, edges, unsupported, working)

    def candidates(self, analysis: DepthEdgeAnalysis, extra_edges=None):
        edges = analysis.edges if extra_edges is None else (analysis.edges | extra_edges.astype(np.uint8))
        candidates = cv2.dilate(edges, self.kernel).astype(bool) & analysis.valid
        candidates[[0, -1], :] = False
        candidates[:, [0, -1]] = False
        return candidates

    def apply(self, analysis: DepthEdgeAnalysis, candidates, protected=None):
        removed = candidates & analysis.unsupported
        if protected is not None:
            removed &= ~protected
        output = analysis.original.copy()
        output[~analysis.valid | removed] = 0.0
        valid_count = int(np.count_nonzero(analysis.valid))
        removed_count = int(np.count_nonzero(removed))
        return DepthEdgeFilterResult(
            depth_m=output, candidate_count=int(np.count_nonzero(candidates)),
            removed_count=removed_count, valid_ratio_before=valid_count / output.size,
            valid_ratio_after=(valid_count-removed_count) / output.size,
        )

    def filter(self, depth_m: np.ndarray) -> DepthEdgeFilterResult:
        analysis = self.analyze(depth_m)
        return self.apply(analysis, self.candidates(analysis))
