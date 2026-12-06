"""Approximate depth-seeded contour extension using existing Python libraries.

Use a smaller image for RGB topology, reject junctions conservatively, and
propagate over direction-compatible neighbours without branch/gap searches.
Final depth rejection and thin-structure protection remain full resolution.
"""
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .rgb_edge_extension import RGBEdgeExtension, ExtensionResult, OFFSETS, gradient_at


class FastRGBEdgeExtension(RGBEdgeExtension):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.scale = float(cfg.get('processing_scale', .5))
        if not np.isfinite(self.scale) or not 0 < self.scale <= 1:
            raise ValueError('rgb_edge_extension.processing_scale must be in (0, 1]')
        self._lift_kernel = np.ones((3, 3), np.uint8)
        self._small = None
        if self.scale < 1:
            small = dict(cfg, processing_scale=1.,
                         overlap_radius_px=int(np.ceil(self.radius*self.scale)),
                         max_extension_steps=max(1, int(np.ceil(self.steps*self.scale))))
            self._small = FastRGBEdgeExtension(small)

    def extend(self, rgb, analysis):
        if not self.enabled or self._small is None or min(analysis.edges.shape) < 4:
            return super().extend(rgb, analysis)
        h, w = analysis.edges.shape
        if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3):
            raise ValueError('RGB extension requires aligned uint8 HxWx3 RGB')
        size = (max(1, int(np.ceil(w*self.scale))), max(1, int(np.ceil(h*self.scale))))
        small_rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        small_depth = cv2.resize(analysis.working, size, interpolation=cv2.INTER_NEAREST)
        # Any source depth edge may seed a low-resolution cell, including thin edges.
        small_edges = (cv2.resize(analysis.edges.astype(np.float32), size,
                                  interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        result = self._small.extend(small_rgb, SimpleNamespace(edges=small_edges, working=small_depth))

        # Snap coarse propagation back onto actual full-resolution RGB edges.
        gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        rgb_edges = cv2.Canny(gx, gy, self.low, self.high, L2gradient=False) // 255

        def lift(mask):
            high = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            return cv2.dilate(high, self._lift_kernel) & rgb_edges

        edges, seeds = lift(result.edges), lift(result.seeds)
        return ExtensionResult(edges, int(np.count_nonzero(seeds)),
                               int(np.count_nonzero(edges & ~seeds)), seeds,
                               rgb_edges & ~edges, lift(result.ambiguous))

    def grow(self, depth_edges, depth_orientation, rgb_edges, rgb_orientation):
        h, w = depth_edges.shape
        rgb_mask = (rgb_edges > 0).astype(np.uint8)
        reached_image = np.zeros_like(rgb_mask)
        seed_image = np.zeros_like(rgb_mask)
        ambiguous_image = np.zeros_like(rgb_mask)

        def result():
            return ExtensionResult(reached_image, int(np.count_nonzero(seed_image)),
                                   int(np.count_nonzero(reached_image & ~seed_image)),
                                   seed_image, rgb_mask & ~reached_image, ambiguous_image)

        if not np.any(depth_edges):
            return result()
        ys, xs = np.nonzero(rgb_mask)
        count = len(ys)
        if not count:
            return result()
        nx, ny, meaningful = gradient_at(rgb_orientation, ys, xs)
        lookup = np.full((h, w), -1, np.int32)
        lookup[ys, xs] = np.arange(count, dtype=np.int32)
        padded = np.pad(lookup, 1, constant_values=-1)
        centers = (ys+1)*(w+2)+xs+1
        offsets = np.asarray([dy*(w+2)+dx for dy, dx in OFFSETS])
        neighbours = padded.ravel()[centers[:, None]+offsets]
        present = neighbours >= 0
        runs = np.count_nonzero(present & ~np.roll(present, 1, axis=1), axis=1)
        junction = (runs >= 3) | (present.sum(axis=1) >= 6)
        walkable = meaningful & ~junction
        # Stop at junctions instead of scoring competing branch pairs.
        ambiguous_image[ys[junction], xs[junction]] = 1
        nearby = cv2.dilate(depth_edges.astype(np.uint8),
                            np.ones((2*self.radius+1, 2*self.radius+1), np.uint8))
        candidates = np.flatnonzero(walkable & (nearby[ys, xs] > 0))
        seeds = np.zeros(count, bool)
        if not len(candidates):
            return result()
        for dy in range(-self.radius, self.radius+1):
            for dx in range(-self.radius, self.radius+1):
                yy, xx = ys[candidates]+dy, xs[candidates]+dx
                local = np.flatnonzero((yy >= 0) & (yy < h) & (xx >= 0) & (xx < w))
                local = local[depth_edges[yy[local], xx[local]] > 0]
                ids = candidates[local]
                if not len(ids):
                    continue
                dnx, dny, valid = gradient_at(depth_orientation, yy[local], xx[local])
                seeds[ids] |= valid & (np.abs(nx[ids]*dnx+ny[ids]*dny) >= self.cos_angle)
        seed_image[ys[seeds], xs[seeds]] = 1
        if not seeds.any():
            return result()

        # Four undirected neighbour pairs cover the same 8-connected pixel grid.
        # No main-branch selection, gap bridging or repeated propagation scans.
        rows, cols = [], []
        for direction in (2, 3, 4, 5):
            dy, dx = OFFSETS[direction]
            source = np.flatnonzero(present[:, direction] & walkable)
            target = neighbours[source, direction]
            length = np.hypot(dy, dx)
            valid = (walkable[target]
                     & (np.abs(nx[source]*nx[target]+ny[source]*ny[target]) >= self.cos_angle)
                     & (np.abs(nx[source]*dx+ny[source]*dy)/length <= self.max_normal_step)
                     & (np.abs(nx[target]*dx+ny[target]*dy)/length <= self.max_normal_step))
            rows.append(source[valid])
            cols.append(target[valid])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        graph = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(count, count))
        distance = dijkstra(graph, directed=False, indices=np.flatnonzero(seeds),
                            min_only=True, limit=self.steps)
        reached = np.isfinite(distance)
        reached_image[ys[reached], xs[reached]] = 1
        return result()
