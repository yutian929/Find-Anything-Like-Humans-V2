"""Align a fixed-size detection OBB using dense surfaces before view-axis alignment.

Uses the original SAM2 mask and shared filtered-depth geometry. Only sampled
one-dimensional grouping; no 3D clustering, resizing/rotation or model inference.
"""
from dataclasses import dataclass
import time

import cv2
import numpy as np

from falhv2.map_maintainer.object_map.runtime_support.frame_geometry import FrameGeometry


@dataclass
class BoxPositionResult:
    corners_camera: np.ndarray
    shifts_camera: np.ndarray
    shifts_m: np.ndarray
    axis_indices: np.ndarray
    inside_before: np.ndarray
    inside_after: np.ndarray
    valid_points: np.ndarray
    band_points: np.ndarray
    surface_positions_m: np.ndarray
    proposed_shifts_m: np.ndarray
    reasons: list[str]
    elapsed_ms: float


class BoxPositionRefiner:
    def __init__(self, cfg):
        self.enabled = cfg.get('enabled', False)
        if not isinstance(self.enabled, bool):
            raise ValueError('bbox_position_refine.enabled must be a boolean')
        sections = dict(
            surface_estimation=dict(front_quantile_low=.05, front_quantile_high=.20,
                                    histogram_bin_m=.0025, max_histogram_bins=4096,
                                    band_width_m=.01, min_band_points=5, min_band_fraction=.02,
                                    min_peak_ratio=1.2, surface_quantile=.5, face_padding_m=.003),
            high_support_adjustment=dict(near_quantile=.01, min_offset_ratio=.2, max_shift_m=.02),
            low_support_adjustment=dict(max_shift_m=.03, min_support_gain=.05),
            dense_surface_alignment=dict(band_width_m=.04, min_band_points=20, min_band_fraction=.30,
                               histogram_bin_m=.0025, max_histogram_bins=4096,
                               surface_quantile=.10, face_padding_m=.003,
                               max_shift_m=.20, min_shift_m=.001,
                               min_inside_ratio_after=.50, min_support_gain=.05, strong_min_inside_ratio=.90,
                               min_tangent_span_m=.03, min_tangent_span_fraction=.2,
                               occupancy_cell_m=.02, min_occupied_cells=9),
            two_cluster_guard=dict(min_cluster_fraction=.2, min_cluster_points=5,
                                   min_gap_m=.02, min_inside_ratio=.8))
        settings = {}
        for group in sections:
            settings[group] = cfg.get(group, {})
            if not isinstance(settings[group], dict):
                raise ValueError(f'bbox_position_refine.{group} must be a mapping')
        self.two_cluster_enabled = settings['two_cluster_guard'].get('enabled', True)
        if not isinstance(self.two_cluster_enabled, bool):
            raise ValueError('bbox_position_refine.two_cluster_guard.enabled must be a boolean')
        self.dense_surface_alignment_enabled = settings['dense_surface_alignment'].get('enabled', True)
        if not isinstance(self.dense_surface_alignment_enabled, bool):
            raise ValueError('bbox_position_refine.dense_surface_alignment.enabled must be a boolean')
        shared = dict(bbox_margin_m=.02, high_support_min_inside_ratio=.5,
                      min_depth_m=.1, max_depth_m=7., min_sam_score=.5, min_points=20,
                      min_shift_m=.001, min_inside_ratio_after=.5,
                      max_stat_points=4096, budget_ms=5.)
        entries = [(name, name, default, cfg.get(name, default)) for name, default in shared.items()]
        for group, defaults in sections.items():
            prefix = ('high_support_' if group == 'high_support_adjustment' else
                      'dense_surface_alignment_' if group == 'dense_surface_alignment' else
                      'two_cluster_' if group == 'two_cluster_guard' else '')
            for name, default in defaults.items():
                # Retain old flattened names for saved configs; nested values win.
                legacy = ({'min_offset_ratio': 'supported_offset_ratio',
                           'max_shift_m': 'supported_max_shift_m'}.get(name)
                          if group == 'high_support_adjustment' else name)
                fallback = cfg.get(legacy, default) if group not in ('two_cluster_guard', 'dense_surface_alignment') else default
                entries.append((f'{group}.{name}', prefix+name, default,
                                settings[group].get(name, fallback)))
        for path, name, default, value in entries:
            if name == 'high_support_min_inside_ratio' and name not in cfg:
                value = settings['high_support_adjustment'].get('min_inside_ratio',
                                                               cfg.get('skip_inside_ratio', default))
            if isinstance(default, int):
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f'bbox_position_refine.{path} must be a positive integer')
            elif (isinstance(value, bool) or not isinstance(value, (int, float))
                  or not np.isfinite(value) or value < 0):
                raise ValueError(f'bbox_position_refine.{path} must be finite and nonnegative')
            setattr(self, name, int(value) if isinstance(default, int) else float(value))
        for name in ('high_support_min_inside_ratio', 'min_sam_score', 'front_quantile_low',
                     'front_quantile_high', 'min_band_fraction', 'surface_quantile',
                     'min_inside_ratio_after', 'min_support_gain', 'high_support_near_quantile',
                     'high_support_min_offset_ratio', 'two_cluster_min_inside_ratio',
                     'dense_surface_alignment_min_band_fraction', 'dense_surface_alignment_min_tangent_span_fraction',
                     'dense_surface_alignment_surface_quantile', 'dense_surface_alignment_min_inside_ratio_after',
                     'dense_surface_alignment_min_support_gain',
                     'dense_surface_alignment_strong_min_inside_ratio'):
            if getattr(self, name) > 1:
                raise ValueError(f'bbox_position_refine.{name} must be in [0, 1]')
        if not (0 < self.min_depth_m < self.max_depth_m
                and self.front_quantile_low < self.front_quantile_high
                and self.histogram_bin_m > 0 and self.band_width_m > 0
                and self.min_peak_ratio > 1
                and 0 <= self.min_shift_m < self.max_shift_m
                and self.min_shift_m < self.high_support_max_shift_m
                and 0 < self.two_cluster_min_cluster_fraction <= .5
                and self.two_cluster_min_gap_m > 0
                and self.dense_surface_alignment_occupancy_cell_m > 0
                and self.dense_surface_alignment_band_width_m > 0
                and self.dense_surface_alignment_min_tangent_span_m > 0
                and self.dense_surface_alignment_min_band_fraction > 0
                and self.dense_surface_alignment_histogram_bin_m > 0
                and 0 <= self.dense_surface_alignment_min_shift_m < self.dense_surface_alignment_max_shift_m
                and self.dense_surface_alignment_strong_min_inside_ratio >= self.dense_surface_alignment_min_inside_ratio_after
                and self.max_stat_points >= self.min_points):
            raise ValueError('bbox_position_refine has inconsistent limits')

    def _keep_two_clusters(self, coordinates, local, half):
        """Protect a captured group using only the bounded statistical sample."""
        if not self.two_cluster_enabled or np.ptp(coordinates) < self.two_cluster_min_gap_m:
            return False
        order = np.argsort(coordinates)
        gaps = np.flatnonzero(np.diff(coordinates[order]) >= self.two_cluster_min_gap_m) + 1
        if not len(gaps):
            return False
        bounds = np.r_[0, gaps, len(coordinates)]
        counts = np.diff(bounds)
        minimum = max(self.two_cluster_min_cluster_points,
                      int(np.ceil(self.two_cluster_min_cluster_fraction * len(coordinates))))
        large = np.flatnonzero(counts >= minimum)
        if len(large) != 2:
            return False
        # Check all three ORIGINAL box axes; no face-alignment or size-fit gate.
        inside = (np.abs(local) <= half).all(axis=1)
        fractions = [float(inside[order[bounds[i]:bounds[i+1]]].mean()) for i in large]
        return (max(fractions) >= self.two_cluster_min_inside_ratio
                and min(fractions) + self.two_cluster_min_inside_ratio <= 1.)

    def _front_surface(self, coordinates):
        """Histogram-window mode in a low-quantile band; near-first tie break."""
        low, high = np.quantile(coordinates,
                                [self.front_quantile_low, self.front_quantile_high])
        selected = coordinates[(coordinates >= low) & (coordinates <= high)]
        required = max(self.min_band_points,
                       int(np.ceil(self.min_band_fraction * len(coordinates))))
        if len(selected) < required:
            return None, len(selected), 'insufficient_front_band'
        origin = np.floor(low / self.histogram_bin_m) * self.histogram_bin_m
        bins = max(1, int(np.floor((high-origin) / self.histogram_bin_m)) + 1)
        if bins > self.max_histogram_bins:
            return None, 0, 'histogram_limit'
        indices = np.clip(np.floor((selected-origin) / self.histogram_bin_m).astype(int),
                          0, bins-1)
        histogram = np.bincount(indices, minlength=bins)
        cumulative = np.r_[0, np.cumsum(histogram)]
        width = max(1, int(np.ceil(self.band_width_m / self.histogram_bin_m)))
        starts = np.arange(bins)
        ends = np.minimum(starts + width, bins)
        counts = cumulative[ends] - cumulative[starts]
        best = int(counts.argmax())
        count = int(counts[best])
        if count < required:
            return None, count, 'insufficient_front_band'
        # Only non-overlapping windows compete; adjacent windows commonly
        # describe the same surface peak. Comparable separated bands are unknown.
        separate = (ends <= best) | (starts >= ends[best])
        competitor = int(counts[separate].max()) if separate.any() else 0
        if competitor and count < self.min_peak_ratio * competitor:
            return None, count, 'ambiguous_front_band'
        band = selected[(indices >= best) & (indices < ends[best])]
        return float(np.quantile(band, self.surface_quantile)), count, ''

    def refine(self, raw_masks, corners, mask_scores, *, frame_geometry: FrameGeometry):
        started = time.perf_counter()
        masks = np.asarray(raw_masks, dtype=bool)
        corners = np.asarray(corners, dtype=np.float32)
        scores = np.asarray(mask_scores)
        if (masks.ndim != 3 or masks.shape[1:] != frame_geometry.depth_m.shape
                or corners.shape != (len(masks), 8, 3) or scores.shape != (len(masks),)):
            raise ValueError('bbox_position_refine expects aligned masks, corners and scores')
        count = len(masks)
        result = BoxPositionResult(
            corners.copy(), np.zeros((count, 3), np.float32), np.zeros(count, np.float32),
            np.full(count, -1, np.int32), np.full(count, np.nan, np.float32),
            np.full(count, np.nan, np.float32), np.zeros(count, np.int32),
            np.zeros(count, np.int32), np.full(count, np.nan, np.float32),
            np.full(count, np.nan, np.float32), ['disabled'] * count, 0.)
        if not self.enabled or not count:
            result.elapsed_ms = (time.perf_counter()-started)*1000
            return result
        valid = frame_geometry.valid_depth(minimum=self.min_depth_m, maximum=self.max_depth_m)
        deadline = started + self.budget_ms/1000 if self.budget_ms else np.inf
        for index, mask in enumerate(masks):
            if time.perf_counter() >= deadline:
                result.reasons[index:] = ['time_budget'] * (count-index)
                break
            box = corners[index]
            edges = box[[1, 3, 4]] - box[0]
            lengths = np.linalg.norm(edges, axis=1)
            if not np.isfinite(box).all() or np.any(lengths <= 1e-5):
                result.reasons[index] = 'invalid_bbox'
                continue
            axes = edges / lengths[:, None]
            center = box.mean(axis=0)
            distance = np.linalg.norm(center)
            if (not np.allclose(axes @ axes.T, np.eye(3), atol=.05)
                    or not np.isfinite(distance) or distance <= 1e-5):
                result.reasons[index] = 'invalid_bbox'
                continue
            if not np.isfinite(scores[index]) or scores[index] < self.min_sam_score:
                result.reasons[index] = 'low_sam_score'
                continue
            left, top, width, height = cv2.boundingRect(mask.view(np.uint8))
            roi = (slice(top, top+height), slice(left, left+width))
            points = frame_geometry.camera[roi][mask[roi] & valid[roi]]
            result.valid_points[index] = len(points)
            if len(points) < self.min_points:
                result.reasons[index] = 'insufficient_points'
                continue
            local = (points-center) @ axes.T
            half = lengths*.5
            bounds = half + self.bbox_margin_m
            # Exact gate over all valid mask points, before statistical sampling.
            inside = (np.abs(local) <= bounds).all(axis=1)
            before = float(inside.mean())
            result.inside_before[index] = result.inside_after[index] = before
            supported = before >= self.high_support_min_inside_ratio
            alignment = axes @ (center/distance)
            axis = int(np.abs(alignment).argmax())
            direction = 1. if alignment[axis] >= 0 else -1.
            result.axis_indices[index] = axis
            sample = local
            if len(sample) > self.max_stat_points:
                sample = sample[np.linspace(0, len(sample)-1, self.max_stat_points, dtype=int)]
            dense = None
            if self.dense_surface_alignment_enabled:
                proposal = self._dense_surface_proposal(sample, half, alignment, deadline)
                if proposal is not None:
                    shifted = local.copy()
                    shifted[:, proposal['axis']] -= proposal['local_shift']
                    after = float((np.abs(shifted) <= bounds).all(axis=1).mean())
                    strict_after = int((np.abs(shifted) <= half).all(axis=1).sum())
                    if (after >= self.dense_surface_alignment_min_inside_ratio_after
                            and after-before >= self.dense_surface_alignment_min_support_gain):
                        dense = dict(proposal,
                                     after=after, strict_after=strict_after, reason='aligned_dense_surface')
            # Only a strongly supported, full-resolution-validated dense result
            # short-circuits the original view-axis estimator.
            chosen = dense
            if dense is None or dense['after'] < self.dense_surface_alignment_strong_min_inside_ratio:
                view = self._view_axis_proposal(local, sample, half, lengths, axis,
                    direction, supported, before, result, index)
                if view is not None and (dense is None or
                        (view['after'], view['strict_after'], -abs(view['local_shift'])) >
                        (dense['after'], dense['strict_after'], -abs(dense['local_shift']))):
                    chosen = view
            if time.perf_counter() >= deadline:
                result.reasons[index:] = ['time_budget'] * (count-index)
                break
            if chosen is None:
                continue
            translation = axes[chosen['axis']]*chosen['local_shift']
            result.corners_camera[index] += translation
            result.shifts_camera[index] = translation
            result.shifts_m[index] = chosen['shift']
            result.proposed_shifts_m[index] = chosen['proposed_shift']
            result.axis_indices[index] = chosen['axis']
            result.surface_positions_m[index] = chosen['surface']
            result.band_points[index] = chosen['band_points']
            result.inside_after[index] = chosen['after']
            result.reasons[index] = chosen['reason']
        result.elapsed_ms = (time.perf_counter()-started)*1000
        return result

    def _view_axis_proposal(self, local, sample, half, lengths, axis, direction,
                            supported, before, result, index):
        """Original view-axis alignment, without mutating the box before selection."""
        coordinates = sample[:, axis]*direction
        if self._keep_two_clusters(coordinates, sample, half):
            result.reasons[index] = 'two_clusters_one_inside'
            return None
        surface, band_points, reason = self._front_surface(coordinates)
        result.band_points[index] = band_points
        if reason:
            result.reasons[index] = reason
            return None
        shift = surface+half[axis]-self.face_padding_m
        result.surface_positions_m[index] = surface
        result.proposed_shifts_m[index] = shift
        proposed_shift = shift
        if supported:
            near_offset = float(np.quantile(coordinates, self.high_support_near_quantile))+half[axis]
            if abs(near_offset) <= self.high_support_min_offset_ratio*lengths[axis]:
                result.reasons[index] = 'already_supported'
                return None
            shift = float(np.clip(shift, -self.high_support_max_shift_m, self.high_support_max_shift_m))
        elif abs(shift) > self.max_shift_m:
            result.reasons[index] = 'shift_limit'
            return None
        if abs(shift) < self.min_shift_m:
            result.reasons[index] = 'negligible_shift'
            return None
        shifted = local.copy()
        shifted[:, axis] -= direction*shift
        after = float((np.abs(shifted) <= half+self.bbox_margin_m).all(axis=1).mean())
        strict_after = int((np.abs(shifted) <= half).all(axis=1).sum())
        if supported and strict_after < int((np.abs(local) <= half).all(axis=1).sum()):
            result.reasons[index] = 'original_support_loss'
            return None
        if (after < self.min_inside_ratio_after or
                (not supported and after-before < self.min_support_gain)):
            result.reasons[index] = 'insufficient_support_gain'
            return None
        return dict(axis=axis, local_shift=direction*shift, shift=shift,
                    proposed_shift=proposed_shift, surface=surface, band_points=band_points,
                    after=after, strict_after=strict_after, reason='aligned')

    def _dense_surface_proposal(self, sample, half, alignment, deadline=np.inf):
        """Align the camera-near face to q10 of a broad outside surface band.

        Uniform limits for every initial support level. The view-axis branch
        alone retains the two-cluster guard and high/low-support rules.
        """
        bounds = half+self.bbox_margin_m
        before = float((np.abs(sample) <= bounds).all(axis=1).mean())
        required = max(self.dense_surface_alignment_min_band_points,
                       int(np.ceil(self.dense_surface_alignment_min_band_fraction*len(sample))))
        best, best_rank = None, None
        for axis in range(3):
            if time.perf_counter() >= deadline:
                return None
            tangents = [a for a in range(3) if a != axis]
            transverse = (np.abs(sample[:, tangents]) <= bounds[tangents]).all(axis=1)
            # Translate toward either side, independently of camera direction.
            for side in (-1, 1):
                selected = transverse & (side*sample[:, axis] > bounds[axis])
                values = sample[selected, axis]
                if len(values) < required:
                    continue
                origin = float(values.min())
                bins = np.floor((values-origin)/self.dense_surface_alignment_histogram_bin_m).astype(int)
                if bins.max()+1 > self.dense_surface_alignment_max_histogram_bins:
                    continue
                histogram = np.bincount(bins)
                cumulative = np.r_[0, np.cumsum(histogram)]
                width = max(1, int(np.ceil(self.dense_surface_alignment_band_width_m/self.dense_surface_alignment_histogram_bin_m)))
                starts = np.arange(len(histogram))
                counts = cumulative[np.minimum(starts+width, len(histogram))]-cumulative[starts]
                start = int(counts.argmax())
                if counts[start] < required:
                    continue
                band = selected.copy()
                band[selected] = (bins >= start) & (bins < start+width)
                plane = sample[band][:, tangents]
                minimum_span = np.maximum(self.dense_surface_alignment_min_tangent_span_m,
                    self.dense_surface_alignment_min_tangent_span_fraction*2*half[tangents])
                if np.any(np.ptp(plane, axis=0) < minimum_span):
                    continue
                cells = np.floor(plane/self.dense_surface_alignment_occupancy_cell_m).astype(np.int64)
                if len(np.unique(cells, axis=0)) < self.dense_surface_alignment_min_occupied_cells:
                    continue
                direction = 1. if alignment[axis] >= 0 else -1.
                surface = float(np.quantile(sample[band, axis]*direction,
                                           self.dense_surface_alignment_surface_quantile))
                proposed_shift = surface+half[axis]-self.dense_surface_alignment_face_padding_m
                shift = float(np.clip(proposed_shift, -self.dense_surface_alignment_max_shift_m,
                                      self.dense_surface_alignment_max_shift_m))
                if abs(shift) < self.dense_surface_alignment_min_shift_m:
                    continue
                shifted = sample.copy()
                shifted[:, axis] -= direction*shift
                after = float((np.abs(shifted) <= bounds).all(axis=1).mean())
                if (after < self.dense_surface_alignment_min_inside_ratio_after
                        or after-before < self.dense_surface_alignment_min_support_gain):
                    continue
                rank = (after, int(band.sum()), -abs(shift))
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best = dict(axis=axis, local_shift=direction*shift, shift=shift,
                                proposed_shift=proposed_shift, surface=surface, band_points=int(band.sum()))
        return best
