"""Depth-seeded RGB contour continuation with tolerant local directions.

RGB edges cannot initiate rejection. Sparse 8-neighbour propagation permits
small turns, selects a clear main branch, and stops ambiguous crossings.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .depth_edge_filter import DFKIDepthEdgeFilter


@dataclass(frozen=True)
class ExtensionResult:
    edges: np.ndarray
    seed_count: int
    extended_count: int
    seeds: np.ndarray
    unused: np.ndarray
    ambiguous: np.ndarray


# Clockwise neighbourhood order: N, NE, E, SE, S, SW, W, NW.
OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
BIN_NORMALS = np.asarray(((1, 0), (0, 1), (.70710678, .70710678), (.70710678, -.70710678)), np.float32)


def _make_junction_pair_constants():
    pairs = []
    for first in range(8):
        for second in range(first+1, 8):
            da, db = np.asarray(OFFSETS[first]), np.asarray(OFFSETS[second])
            norm_a, norm_b = np.linalg.norm(da), np.linalg.norm(db)
            alignment = -float(da@db)/(norm_a*norm_b)
            if alignment < .707106:
                continue
            da.setflags(write=False)
            db.setflags(write=False)
            pairs.append((first, second, da, db, alignment, norm_a, norm_b))
    return tuple(pairs)


_JUNCTION_PAIR_CONSTANTS = _make_junction_pair_constants()


def gradient_at(orientation, ys, xs):
    """Actual gradients in production; four-bin inputs retained for fixtures."""
    if isinstance(orientation, tuple):
        gx, gy = orientation[0][ys, xs].astype(np.float32), orientation[1][ys, xs].astype(np.float32)
    else:
        bins = orientation[ys, xs]
        values = BIN_NORMALS[np.minimum(bins, 3)]
        gx, gy = values[:, 0].copy(), values[:, 1].copy()
        gx[bins > 3] = 0
        gy[bins > 3] = 0
    norm = np.hypot(gx, gy)
    valid = norm > 1e-6
    return (np.divide(gx, norm, out=np.zeros_like(gx), where=valid),
            np.divide(gy, norm, out=np.zeros_like(gy), where=valid), valid)


class RGBEdgeExtension:
    def __init__(self, cfg):
        self.enabled = bool(cfg.get('enabled', True))
        self.radius = DFKIDepthEdgeFilter._integer(cfg, 'overlap_radius_px', 1, 0, 3)
        self.gap = DFKIDepthEdgeFilter._integer(cfg, 'max_gap_px', 1, 0, 2)
        self.branch_margin = float(cfg.get('branch_score_margin', .12))
        if not np.isfinite(self.branch_margin) or not 0 <= self.branch_margin <= 1:
            raise ValueError('branch_score_margin must be in [0, 1]')
        self.steps = DFKIDepthEdgeFilter._integer(cfg, 'max_extension_steps', 16, 1, 128)
        angle = float(cfg.get('direction_tolerance_deg', 35))
        if not np.isfinite(angle) or not 0 < angle < 60:
            raise ValueError('direction_tolerance_deg must be in (0, 60)')
        self.cos_angle = np.cos(np.deg2rad(angle))
        # Digital contours sometimes require a diagonal step even where the
        # measured tangent is vertical. This still excludes pure sideways steps.
        self.max_normal_step = np.sin(np.deg2rad(50))
        self.low = float(cfg.get('canny_low', 60))
        self.high = float(cfg.get('canny_high', 120))
        if not (np.isfinite(self.low) and np.isfinite(self.high) and 0 < self.low < self.high):
            raise ValueError('RGB Canny thresholds must satisfy 0 < low < high')

    def grow(self, depth_edges, depth_orientation, rgb_edges, rgb_orientation):
        shape = depth_edges.shape
        reached_image = np.zeros(shape, np.uint8)
        seed_image = np.zeros(shape, np.uint8)
        ambiguous_image = np.zeros(shape, np.uint8)
        rgb_mask = (rgb_edges > 0).astype(np.uint8)

        def result(seed_count=0):
            return ExtensionResult(reached_image, seed_count,
                                   int(np.count_nonzero(reached_image & ~seed_image)),
                                   seed_image, rgb_mask & ~reached_image, ambiguous_image)

        ys, xs = np.nonzero(rgb_mask)
        count = len(ys)
        if not count or not np.any(depth_edges):
            return result()
        height, width = shape
        lookup = np.full(shape, -1, np.int32)
        lookup[ys, xs] = np.arange(count, dtype=np.int32)
        # A one-pixel sentinel border represents every out-of-image neighbour.
        # Gather all eight directions in their original order in one operation.
        padded_lookup = np.pad(lookup, 1, constant_values=-1)
        centers = (ys+1)*(width+2)+(xs+1)
        offsets = np.asarray([dy*(width+2)+dx for dy, dx in OFFSETS])
        neighbours = padded_lookup.ravel()[centers[:, None]+offsets[None, :]]
        del padded_lookup, centers, offsets
        present = neighbours >= 0
        safe = np.maximum(neighbours, 0)
        nx, ny, meaningful = gradient_at(rgb_orientation, ys, xs)
        runs = np.count_nonzero(present & ~np.roll(present, 1, axis=1), axis=1)
        junction = (runs >= 3) | (present.sum(axis=1) >= 6)
        junction_keep = np.zeros_like(present)
        ambiguous = np.zeros(count, bool)
        junction_ids = np.flatnonzero(junction)
        # At a T/crossing, find the best opposite pair supported by the two
        # neighbours' gradients. The junction gradient itself may be mixed.
        if len(junction_ids):
            pairs, pair_scores = [], []
            for first, second, da, db, alignment, norm_a, norm_b in _JUNCTION_PAIR_CONSTANTS:
                aa, bb = safe[junction_ids, first], safe[junction_ids, second]
                pa = np.abs(nx[aa]*da[1]+ny[aa]*da[0])/norm_a
                pb = np.abs(nx[bb]*db[1]+ny[bb]*db[0])/norm_b
                coherent = np.abs(nx[aa]*nx[bb]+ny[aa]*ny[bb]) >= self.cos_angle
                valid = (present[junction_ids, first] & present[junction_ids, second]
                         & meaningful[aa] & meaningful[bb] & coherent
                         & (pa <= self.max_normal_step) & (pb <= self.max_normal_step))
                pair_scores.append(np.where(valid, .6*alignment+.2*(1-pa)+.2*(1-pb), -np.inf))
                pairs.append((first, second))
            scores = np.stack(pair_scores, axis=1)
            ordering = np.argsort(scores, axis=1)
            best = ordering[:, -1]
            best_score = scores[np.arange(len(best)), best]
            second_score = scores[np.arange(len(best)), ordering[:, -2]]
            accepted = np.isfinite(best_score) & (best_score > second_score+self.branch_margin)
            ambiguous[junction_ids[~accepted]] = True
            for pair_id, (first, second) in enumerate(pairs):
                ids = junction_ids[accepted & (best == pair_id)]
                if not len(ids):
                    continue
                junction_keep[ids, first] = junction_keep[ids, second] = True
                aa, bb = safe[ids, first], safe[ids, second]
                sign = np.where(nx[aa]*nx[bb]+ny[aa]*ny[bb] >= 0, 1., -1.)
                mx, my = nx[aa]+sign*nx[bb], ny[aa]+sign*ny[bb]
                length = np.hypot(mx, my)
                nx[ids], ny[ids] = mx/length, my/length
                meaningful[ids] = True
        ambiguous_image[ys[ambiguous], xs[ambiguous]] = 1
        walkable = meaningful & ~ambiguous
        seeds = np.zeros(count, bool)
        nearby_depth = cv2.dilate(depth_edges.astype(np.uint8),
                                  np.ones((2*self.radius+1, 2*self.radius+1), np.uint8))
        seed_candidates = np.flatnonzero(walkable & (nearby_depth[ys, xs] > 0))
        for dy in range(-self.radius, self.radius+1):
            for dx in range(-self.radius, self.radius+1):
                yy, xx = ys[seed_candidates]+dy, xs[seed_candidates]+dx
                inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
                local = np.flatnonzero(inside)
                local = local[depth_edges[yy[local], xx[local]] > 0]
                ids = seed_candidates[local]
                if not len(ids):
                    continue
                dnx, dny, valid = gradient_at(depth_orientation, yy[local], xx[local])
                seeds[ids] |= valid & (np.abs(nx[ids]*dnx+ny[ids]*dny) >= self.cos_angle)
        seed_image[ys[seeds], xs[seeds]] = 1
        if not seeds.any():
            return result()
        links = present & walkable[:, None] & walkable[safe]
        scores = np.full((count, 8), -np.inf, np.float32)
        projection = np.zeros_like(scores)
        for index, (dy, dx) in enumerate(OFFSETS):
            other = safe[:, index]
            length = np.hypot(dy, dx)
            angle_match = np.abs(nx*nx[other]+ny*ny[other])
            normal_here = np.abs(nx*dx+ny*dy)/length
            normal_there = np.abs(nx[other]*dx+ny[other]*dy)/length
            links[:, index] &= ((angle_match >= self.cos_angle)
                               & (normal_here <= self.max_normal_step)
                               & (normal_there <= self.max_normal_step))
            projection[:, index] = (-ny*dx+nx*dy)/length
            # Enter a junction only from its chosen pair: a texture branch
            # cannot use a diagonal shortcut to bypass the selected main line.
            target_junction = np.flatnonzero(junction[other])
            if len(target_junction):
                target = other[target_junction]
                # A neighbouring pixel can only point back through the
                # opposite of this fixed 8-neighbour direction.
                allowed = junction_keep[target, (index + 4) % 8]
                links[target_junction, index] &= allowed
            scores[:, index] = np.where(links[:, index], .7*np.abs(projection[:, index])+.3*angle_match, -np.inf)
        links[junction] &= junction_keep[junction]
        chosen = np.zeros_like(links)
        need_gap = []
        # One best continuation per tangent half. Adjacent staircase pixels
        # are alternative steps along the same contour, not separate branches.
        for side in (-1, 1):
            forward = side*projection > 0
            options = np.where(links & forward, scores, -np.inf)
            best = np.argmax(options, axis=1)
            valid = np.isfinite(options[np.arange(count), best])
            normal = valid & ~junction
            chosen[np.flatnonzero(normal), best[normal]] = True
            # A gap is a missing RGB continuation, not an opportunity to jump
            # past an existing contour that failed its angular check.
            forward_rgb = np.any(present & forward, axis=1)
            need_gap.append(~forward_rgb & walkable & ~junction)
        chosen[junction] = links[junction]
        source, direction = np.nonzero(chosen)
        destination = neighbours[source, direction]
        rows, cols, costs = [source], [destination], [np.ones(len(source), np.float32)]
        gap_records = []
        # Only missing forward directions may seek a short bridge. Every
        # intervening pixel must lack an RGB edge; never jump across a fork.
        for side, needed in zip((-1, 1), need_gap):
            ids = np.flatnonzero(needed)
            if not self.gap or not len(ids):
                continue
            best_score = np.full(len(ids), -np.inf, np.float32)
            best_target = np.full(len(ids), -1, np.int32)
            best_direction = np.zeros(len(ids), np.int8)
            best_length = np.zeros(len(ids), np.int8)
            for distance in range(2, self.gap+2):
                for direction, (dy, dx) in enumerate(OFFSETS):
                    yy, xx = ys[ids]+distance*dy, xs[ids]+distance*dx
                    inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
                    local = np.flatnonzero(inside)
                    target = lookup[yy[local], xx[local]]
                    local, target = local[target >= 0], target[target >= 0]
                    if not len(local):
                        continue
                    src = ids[local]
                    length = np.hypot(dy, dx)
                    move = side*(-ny[src]*dx+nx[src]*dy)/length
                    angle_match = np.abs(nx[src]*nx[target]+ny[src]*ny[target])
                    valid = ((move > 0) & walkable[target] & ~junction[target]
                             & (angle_match >= self.cos_angle)
                             & (np.abs(nx[src]*dx+ny[src]*dy)/length < np.sin(np.deg2rad(25)))
                             & (np.abs(nx[target]*dx+ny[target]*dy)/length < np.sin(np.deg2rad(25))))
                    for step in range(1, distance):
                        valid &= rgb_mask[ys[src]+step*dy, xs[src]+step*dx] == 0
                    score = .7*move+.3*angle_match-.05*(distance-1)
                    improve = valid & (score > best_score[local])
                    selected = local[improve]
                    best_score[selected] = score[improve]
                    best_target[selected] = target[improve]
                    best_direction[selected] = direction
                    best_length[selected] = distance
            valid = best_target >= 0
            rows.append(ids[valid]); cols.append(best_target[valid]); costs.append(best_length[valid].astype(np.float32))
            gap_records.append((ids[valid], best_target[valid], best_direction[valid], best_length[valid]))
        # Single sparse shortest-distance propagation, so an 81-step limit does
        # not require 81 repeated scans. Gap travel costs its actual step length.
        graph = csr_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(count, count))
        distance = dijkstra(graph, directed=True, indices=np.flatnonzero(seeds), min_only=True, limit=self.steps)
        reached = np.isfinite(distance)
        reached_image[ys[reached], xs[reached]] = 1
        for source, target, direction, length in gap_records:
            used = reached[source] & reached[target] & (distance[source]+length <= self.steps)
            for step in range(1, self.gap+1):
                selected = used & (length > step)
                offsets = np.asarray(OFFSETS)[direction[selected]]
                reached_image[ys[source[selected]]+step*offsets[:, 0], xs[source[selected]]+step*offsets[:, 1]] = 1
        return result(int(seeds.sum()))

    def extend(self, rgb, analysis):
        empty = ExtensionResult(np.zeros(analysis.edges.shape, np.uint8), 0, 0,
                                np.zeros(analysis.edges.shape, np.uint8),
                                np.zeros(analysis.edges.shape, np.uint8), np.zeros(analysis.edges.shape, np.uint8))
        if not self.enabled:
            return empty
        if rgb.dtype != np.uint8 or rgb.shape != (*analysis.edges.shape, 3):
            raise ValueError('RGB extension requires aligned uint8 HxWx3 RGB')
        gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        rgb_edges = cv2.Canny(gx, gy, self.low, self.high, L2gradient=False) // 255
        if not np.any(analysis.edges):
            return ExtensionResult(empty.edges, 0, 0, empty.seeds, rgb_edges, empty.ambiguous)
        depth = analysis.working
        dx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
        return self.grow(analysis.edges, (dx, dy), rgb_edges, (gx, gy))
