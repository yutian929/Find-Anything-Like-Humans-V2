"""Weighted temporal OBB estimates and volume-based candidate confirmation."""
from itertools import combinations, permutations, product

import numpy as np
from scipy.spatial import ConvexHull, QhullError


_PERMUTATIONS = np.asarray(list(permutations(range(3))), dtype=np.intp)
_UNIT_CORNERS = np.asarray(list(product((-.5, .5), repeat=3)))
_PLANE_TRIPLES = np.asarray(list(combinations(range(12), 3)), dtype=np.intp)


def box_coverage(estimate, historical):
    """Intersection volume / historical volume, including rotated OBBs.

    Solve in the historical unit cube to avoid cancellation at large map
    coordinates. Intersection vertices are intersections of three of 12 planes.
    """
    extent = np.asarray(historical.extent, dtype=np.float64)
    if not np.isfinite(extent).all() or np.any(extent <= 0):
        return 0.
    transform = (extent[:, None] * historical.axes) @ estimate.axes.T
    offset = (np.asarray(historical.center, dtype=np.float64)
              - np.asarray(estimate.center, dtype=np.float64)) @ estimate.axes.T
    normals = np.concatenate((np.eye(3), -np.eye(3), transform.T, -transform.T))
    bounds = np.concatenate((np.full(6, .5), estimate.extent*.5-offset,
                             estimate.extent*.5+offset))
    # Common full-containment/disjoint cases do not need a convex hull.
    distances = _UNIT_CORNERS @ normals.T - bounds
    if np.all(distances <= 1e-7):
        return 1.
    if np.any(np.all(distances[:, 6:] > 1e-7, axis=0)):
        return 0.
    matrices = normals[_PLANE_TRIPLES]
    valid = np.abs(np.linalg.det(matrices)) > 1e-10
    matrices = matrices[valid]
    rhs = bounds[_PLANE_TRIPLES[valid]]
    vertices = np.linalg.solve(matrices, rhs[..., None])[..., 0]
    vertices = vertices[np.all(vertices @ normals.T <= bounds+1e-7, axis=1)]
    if len(vertices) < 4:
        return 0.
    try:
        return float(np.clip(ConvexHull(vertices).volume, 0., 1.))
    except QhullError:  # Touching faces/edges have zero volume.
        return 0.


def _weighted_median(values, weights):
    result = []
    for column in np.asarray(values).T:
        order = np.argsort(column, kind='stable')
        sorted_values, cumulative = column[order], np.cumsum(weights[order])
        midpoint = cumulative[-1]*.5
        index = int(np.searchsorted(cumulative, midpoint))
        value = sorted_values[index]
        if np.isclose(cumulative[index], midpoint) and index+1 < len(column):
            value = (value+sorted_values[index+1])*.5
        result.append(value)
    return np.asarray(result)


class CandidateGeometry:
    def __init__(self, cfg):
        self.cfg = cfg
        settings = cfg.get('candidate_geometry', {})
        if not isinstance(settings, dict):
            raise ValueError('instance_tracking.candidate_geometry must be a mapping')
        self.settings = dict(max_samples=16, surface_points=128,
                             complete_view_weight=3., min_box_coverage=.60,
                             min_history_coverage=.50)
        self.settings.update(settings)
        for name in ('max_samples', 'surface_points'):
            value = self.settings[name]
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 3:
                raise ValueError(f'candidate_geometry.{name} must be an integer >= 3')
        for name in ('complete_view_weight', 'min_box_coverage', 'min_history_coverage'):
            value = self.settings[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float, np.number))
                    or not np.isfinite(value)
                    or (name == 'complete_view_weight' and value <= 1)
                    or (name != 'complete_view_weight' and not 0 < value <= 1)):
                raise ValueError(f'candidate_geometry.{name} is invalid')

    def update(self, candidate, observation, raw_window=None):
        """Keep all recent qualified boxes; clipping changes weight, not admission.

        raw_window is accepted for replay compatibility but does not filter the
        history: the old position/size suffix must not discard clipped evidence.
        """
        history = candidate.geometry_history
        candidate.geometry_evidence = dict(ready=False, reason='unqualified_observation')
        if not observation.qualified:
            history.clear()
            return
        box = observation.bbox_world
        if history and observation.timestamp_ns < history[-1]['timestamp_ns']:
            history.clear()
        points = observation.reference.points_world
        limit = self.settings['surface_points']
        if len(points) > limit:
            points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
        points = np.array(points, dtype=np.float32, copy=True)
        points.flags.writeable = False
        reference = observation.reference
        surface = type(reference)(None, points, reference.camera_world.copy(), reference.quality,
                                  True, source_frame_id=observation.frame_id,
                                  source_timestamp_ns=observation.timestamp_ns)
        history.append(dict(timestamp_ns=observation.timestamp_ns, frame_id=observation.frame_id,
                            center=box.center.copy(), axes=box.axes.copy(), extent=box.extent.copy(),
                            truncated=observation.truncated, quality=reference.quality, surface=surface))
        history[:] = history[-len(candidate.history):]
        self._estimate(candidate, history)

    def _estimate(self, candidate, records):
        if not records:
            candidate.geometry_evidence = dict(ready=False, reason='no_geometry_records')
            return
        all_records = records
        complete_count = sum(not r['truncated'] for r in records)
        if len(records) > self.settings['max_samples']:
            indices = np.linspace(0, len(records)-1, self.settings['max_samples'], dtype=int)
            # A lone complete view must retain its vote even when subsampling.
            if complete_count and not any(not records[i]['truncated'] for i in indices):
                complete_index = next(i for i in reversed(range(len(records))) if not records[i]['truncated'])
                indices[np.argmin(np.abs(indices-complete_index))] = complete_index
                indices.sort()
            records = [records[i] for i in indices]
        centers = np.asarray([r['center'] for r in records], dtype=np.float64)
        axes = np.asarray([r['axes'] for r in records], dtype=np.float64)
        extents = np.asarray([r['extent'] for r in records], dtype=np.float64)
        weights = np.asarray([1. if r['truncated'] else self.settings['complete_view_weight']
                              for r in records])
        count = len(records)
        # Align undirected/permuted axes, then choose a weighted representative.
        dots = np.abs(np.einsum('iaj,kbj->ikab', axes, axes))
        angles = np.arccos(np.clip(dots[:, :, np.arange(3), _PERMUTATIONS], 0., 1.))
        ratios = extents[:, None, None, :]/extents[None, :, _PERMUTATIONS]
        costs = angles.mean(axis=-1) + np.abs(np.log(ratios)).mean(axis=-1)
        permutation = costs.argmin(axis=-1)
        rows, cols = np.indices((count, count))
        distances = np.linalg.norm(centers[:, None]-centers[None, :], axis=-1)
        scale = max(float(np.median(np.linalg.norm(extents, axis=1))), 1e-6)
        costs = costs[rows, cols, permutation] + distances/scale
        medoid = int(np.argmin(costs @ weights))
        basis, origin = axes[medoid], centers[medoid]
        aligned = np.take_along_axis(extents, _PERMUTATIONS[permutation[medoid]], axis=1)
        center = origin + np.linalg.solve(basis, _weighted_median((centers-origin) @ basis.T, weights))
        extent = _weighted_median(aligned, weights)
        candidate.bbox = type(candidate.bbox)(center.astype(np.float32), basis.astype(np.float32),
                                              extent.astype(np.float32))
        candidate.bbox_truncated = complete_count == 0
        coverage = self.coverage_evidence(candidate)
        span = (all_records[-1]['timestamp_ns']-all_records[0]['timestamp_ns'])/1e9
        ready = (len(all_records) >= int(self.cfg.get('min_support', 3))
                 and span >= self.cfg.get('min_support_span_sec', .5))
        candidate.geometry_evidence = dict(ready=bool(ready),
            reason='weighted_median' if ready else 'insufficient_support',
            available_count=len(all_records), complete_count=complete_count, sample_count=count,
            span_sec=span, representative_frame_id=records[medoid]['frame_id'], **coverage)

    def coverage_evidence(self, candidate):
        """Every retained qualified box votes once, including clipped boxes."""
        ratios = [box_coverage(candidate.bbox, type(candidate.bbox)(
            np.asarray(r['center']), np.asarray(r['axes']), np.asarray(r['extent'])))
            for r in candidate.geometry_history]
        covered = sum(ratio+1e-7 >= self.settings['min_box_coverage'] for ratio in ratios)
        fraction = covered/len(ratios) if ratios else 0.
        return dict(box_coverages=ratios, covered_count=covered, history_count=len(ratios),
                    covered_fraction=fraction, min_box_coverage=self.settings['min_box_coverage'],
                    min_history_coverage=self.settings['min_history_coverage'],
                    coverage_ready=bool(ratios and fraction >= self.settings['min_history_coverage']))
