"""Raw/refined depth disagreement, used as a gate without modifying geometry."""
from dataclasses import dataclass

import numpy as np

from .reference_projection import FrameReferenceProjector


@dataclass
class DepthComparison:
    difference_m: np.ndarray  # NaN means either depth is invalid.
    comparable: np.ndarray
    large_difference: np.ndarray
    refined_depth: np.ndarray
    raw_depth: np.ndarray | None = None  # Shared input, no additional image copy.


class DepthReliability:
    def __init__(self, cfg):
        if not isinstance(cfg, dict):
            raise ValueError('presence_check.depth_reliability must be a mapping')
        self.settings = dict(enabled=False, allow_joint_clearance=True,
                             abs_threshold_m=.10, relative_threshold=.02,
                             max_large_diff_ratio=.50, min_comparable_points=20,
                             min_comparable_fraction=.40)
        self.settings.update(cfg)
        for name in ('enabled', 'allow_joint_clearance'):
            if not isinstance(self.settings[name], bool):
                raise ValueError(f'depth_reliability.{name} must be boolean')
        for name in ('abs_threshold_m', 'relative_threshold', 'max_large_diff_ratio',
                     'min_comparable_fraction'):
            value = self.settings[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value) or value < 0
                    or (name.endswith(('ratio', 'fraction')) and value > 1)):
                raise ValueError(f'invalid depth_reliability.{name}')
        value = self.settings['min_comparable_points']
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError('depth_reliability.min_comparable_points must be a positive integer')

    @staticmethod
    def compare(raw, refined, *, abs_threshold_m=.10, relative_threshold=.02):
        raw, refined = np.asarray(raw), np.asarray(refined)
        if raw.shape != refined.shape or raw.ndim != 2:
            raise ValueError('raw and refined depths must have matching HxW shapes')
        comparable = np.isfinite(raw) & np.isfinite(refined) & (raw > 0) & (refined > 0)
        difference = np.full(raw.shape, np.nan, np.float32)
        np.subtract(refined, raw, out=difference, where=comparable)
        np.abs(difference, out=difference)
        large = comparable & (difference > abs_threshold_m + relative_threshold * raw)
        return DepthComparison(difference, comparable, large, refined, raw)

    def build(self, raw, refined):
        return self.compare(raw, refined, abs_threshold_m=self.settings['abs_threshold_m'],
                            relative_threshold=self.settings['relative_threshold'])

    def assess(self, frame, reference, comparison, near_plane, *, observed_depth=None, thresholds=None,
               projector=None):
        """Exclude closer foreground before assessing disagreement on remaining rays."""
        thresholds = thresholds or {}
        h, w = comparison.comparable.shape
        projection = (projector if projector is not None else FrameReferenceProjector()).project(
            frame, reference, near_plane, (h, w), require_finite=True)
        pixels = projection.pixels
        observed_depth = comparison.refined_depth if observed_depth is None else observed_depth
        observed = observed_depth.ravel()[pixels]
        expected = projection.expected
        valid = np.isfinite(observed) & (observed > thresholds.get('min_depth_m', .1))
        maximum = thresholds.get('max_depth_m')
        if maximum is not None:
            valid &= observed <= maximum
        tolerance = (thresholds.get('depth_tolerance_m', .06)
                     + thresholds.get('depth_relative_tolerance', .02)*expected)
        nearer = valid & (observed-expected < -tolerance)
        remaining = valid & ~nearer
        remaining_pixels = pixels[remaining]
        valid_count = int(valid.sum())
        valid_fraction = valid_count / len(pixels) if len(pixels) else 0.
        near_ratio = float(nearer.sum()/valid_count) if valid_count else None
        cell = thresholds.get('support_cell_size_px', 8)
        cells = np.unique((pixels[valid]//w//cell)*((w+cell-1)//cell)
                          + pixels[valid]%w//cell).size
        supported = (valid_count >= thresholds.get('min_depth_points', 20)
                     and valid_fraction >= thresholds.get('min_valid_fraction', .4)
                     and cells >= thresholds.get('min_support_cells', 4))
        count = int(comparison.comparable.ravel()[remaining_pixels].sum())
        fraction = count / len(remaining_pixels) if len(remaining_pixels) else 0.
        large = int(comparison.large_difference.ravel()[remaining_pixels].sum())
        ratio = large / count if count else None
        reason = None
        if supported and near_ratio > thresholds.get('occlusion_ratio', .8):
            reason = 'foreground_depth'
        elif (not supported or count < self.settings['min_comparable_points']
              or fraction < self.settings['min_comparable_fraction']):
            reason = 'insufficient_depth_comparison'
        elif ratio >= self.settings['max_large_diff_ratio']:
            reason = 'unreliable_depth_refinement'
        diagnostics = dict(projected_points=len(pixels), valid_points=valid_count,
                            valid_fraction=valid_fraction, support_cells=int(cells),
                            nearer_ratio=near_ratio, remaining_points=int(remaining.sum()),
                            depth_comparable_points=count, depth_comparable_fraction=fraction,
                            depth_large_diff_ratio=ratio)
        if reason in BLOCKED_DEPTH_REASONS:
            diagnostics['depth_learning_blocked'] = True
        if (reason == 'unreliable_depth_refinement' and self.settings['allow_joint_clearance']
                and comparison.raw_depth is not None):
            diagnostics.update(self.joint_clearance(
                expected, observed, comparison.raw_depth.ravel()[pixels], pixels, w,
                projected_count=len(pixels), thresholds=thresholds))
        return reason, diagnostics

    def joint_clearance(self, expected, observed, raw, pixels, width, *, projected_count, thresholds):
        """Require both depths to clear the same visible historical rays.

        Called from the refinement exception and every proposed depth-negative;
        callers reuse their own projection, without another image/model pass.
        """
        result = dict(depth_joint_checked=True, depth_joint_clearance=False,
                      depth_joint_reason='raw_depth_unavailable')
        if raw is None:
            return result
        minimum = thresholds.get('min_depth_m', .1)
        shared = np.isfinite(observed) & (observed > minimum) & np.isfinite(raw) & (raw > minimum)
        maximum = thresholds.get('max_depth_m')
        if maximum is not None:
            shared &= (observed <= maximum) & (raw <= maximum)
        tolerance = (thresholds.get('depth_tolerance_m', .06)
                     + thresholds.get('depth_relative_tolerance', .02)*expected)
        joint_nearer = shared & ((observed-expected < -tolerance) | (raw-expected < -tolerance))
        remaining = shared & ~joint_nearer
        raw_far = remaining & (raw-expected > tolerance)
        filtered_far = remaining & (observed-expected > tolerance)
        farther = raw_far & filtered_far
        count, remaining_count, farther_count = int(shared.sum()), int(remaining.sum()), int(farther.sum())
        ratio = farther_count / remaining_count if remaining_count else 0.
        cell = thresholds.get('support_cell_size_px', 8)
        far_pixels = pixels[farther]
        cells = np.unique((far_pixels//width//cell)*((width+cell-1)//cell)
                          + far_pixels%width//cell).size
        supported = (count >= max(thresholds.get('min_depth_points', 20), self.settings['min_comparable_points'])
                     and count / max(projected_count, 1) >= thresholds.get('min_valid_fraction', .4)
                     and remaining_count >= thresholds.get('min_remaining_points', 20))
        near_ratio = float(joint_nearer.sum()/count) if count else None
        occluded = count > 0 and joint_nearer.sum() > thresholds.get('occlusion_ratio', .8)*count
        # Remaining-ray clearance cannot invalidate the whole instance when a
        # substantial part of its historical surface is hidden in either depth.
        occlusion_fallback = count > 0 and joint_nearer.sum() >= thresholds.get('occlusion_fallback_ratio', .4)*count
        enough_far = (farther_count >= thresholds.get('min_remaining_points', 20)
                      and cells >= max(thresholds.get('min_support_cells', 4),
                                       thresholds.get('min_remaining_support_cells', 4)))
        allowed = supported and not occlusion_fallback and not occluded and enough_far and ratio >= thresholds.get('absence_ratio', .75)
        reason = ('joint_surface_cleared' if allowed else 'joint_foreground_depth' if occluded
                  else 'joint_occlusion_fallback' if occlusion_fallback
                  else 'insufficient_joint_depth' if not supported
                  else 'raw_filtered_clearance_disagreement' if ratio < thresholds.get('absence_ratio', .75)
                  else 'insufficient_joint_clearance_support')
        result.update(depth_joint_clearance=bool(allowed), depth_joint_reason=reason,
                      depth_joint_nearer_ratio=near_ratio,
                      depth_joint_valid_points=count, depth_joint_remaining_points=remaining_count,
                      depth_joint_farther_ratio=ratio, depth_joint_farther_points=farther_count,
                      depth_joint_support_cells=int(cells),
                      depth_raw_farther_ratio=float(raw_far.sum()/remaining_count) if remaining_count else None,
                      depth_filtered_farther_ratio=float(filtered_far.sum()/remaining_count) if remaining_count else None)
        return result


BLOCKED_DEPTH_REASONS = frozenset(('unreliable_depth_refinement', 'insufficient_depth_comparison'))
