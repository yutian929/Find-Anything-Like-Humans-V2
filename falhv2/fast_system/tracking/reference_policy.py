"""Small trusted gallery and one pending reference per tracked instance.

Association is not permission to replace an object's measured surface. All
gallery mutations, including promotion and geometry repair, go through here.
"""
import weakref

import numpy as np
from scipy.spatial import cKDTree


class ReferencePolicy:
    def __init__(self, cfg, sample_surface):
        self.cfg = cfg
        self.sample_surface = sample_surface
        settings = cfg.get('reference_update', {})
        if not isinstance(settings, dict):
            raise ValueError('instance_tracking.reference_update must be a mapping')
        self.settings = dict(max_sample_points=512, retain_coverage=.85,
                             same_view_distance_ratio=1.5, pending_max_gap_sec=2.,
                             max_new_surface_fraction=.25, min_mask_coverage=.85,
                             max_foreign_surface_fraction=.10, min_depth_agreement=.60,
                             min_volume_support=.90, surface_growth_ratio=1.15,
                             min_bridge_coverage=.20)
        self.settings.update(settings)
        for name, value in self.settings.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float, np.number))
                    or not np.isfinite(value) or value <= 0):
                raise ValueError(f'reference_update.{name} must be positive and finite')
        if (not isinstance(self.settings['max_sample_points'], (int, np.integer))
                or self.settings['retain_coverage'] > 1
                or self.settings['same_view_distance_ratio'] <= 1):
            raise ValueError('invalid reference_update sample count, coverage or distance ratio')
        for name in ('max_new_surface_fraction', 'min_mask_coverage',
                     'max_foreign_surface_fraction', 'min_depth_agreement',
                     'min_volume_support', 'min_bridge_coverage'):
            if self.settings[name] > 1:
                raise ValueError(f'reference_update.{name} must be <= 1')
        if self.settings['surface_growth_ratio'] <= 1:
            raise ValueError('reference_update.surface_growth_ratio must exceed 1')
        self._samples = {}

    def sample(self, reference):
        key = id(reference)
        cached = self._samples.get(key)
        if cached is not None and cached[0]() is reference and cached[1]() is reference.points_world:
            return cached[2], cached[3]
        points = self.sample_surface(reference)
        limit = self.settings['max_sample_points']
        if len(points) > limit:
            points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
        # Rotation-independent two-dimensional spread, for display/coverage ties.
        if len(points) > 2:
            eigenvalues = np.maximum(np.linalg.eigvalsh(np.cov(points, rowvar=False)), 0.)
            area = float(np.sqrt(eigenvalues[-1]*eigenvalues[-2]))
        else:
            area = 0.
        cache = self._samples

        def collected(unused, key=key, cache=cache):
            cache.pop(key, None)

        cache[key] = (weakref.ref(reference, collected), weakref.ref(reference.points_world, collected),
                      points, area)
        return points, area

    @staticmethod
    def similarity(a, b):
        if a.feature is None or b.feature is None:
            return -1.
        return float(a.feature @ b.feature)

    def view_distances(self, references, center):
        vectors = np.asarray([r.camera_world for r in references])-center
        lengths = np.maximum(np.linalg.norm(vectors, axis=1), 1e-8)
        directions = vectors/lengths[:, None]
        cosine = np.clip(directions @ directions.T, -1., 1.)
        ratios = np.maximum(lengths[:, None]/lengths, lengths/lengths[:, None])
        distance = (1.-cosine)/.04 + np.log(ratios)/np.log(self.settings['same_view_distance_ratio'])
        return distance, (cosine > .96) & (ratios < self.settings['same_view_distance_ratio'])

    @staticmethod
    def metrics(reference):
        # Old recordings lack metrics; do not reinterpret their detector score.
        values = getattr(reference, 'metrics', {})
        return dict(depth_validity=values.get('depth_validity', 0.),
                    geometry_support=values.get('geometry_support', 0.),
                    depth_agreement=values.get('depth_agreement', 1.),
                    completeness=values.get('completeness', float(reference.truncated is False)),
                    resolution=values.get('resolution', 0.))

    def rank(self, reference):
        values = self.metrics(reference)
        return tuple(values[k] for k in ('completeness', 'depth_agreement', 'depth_validity', 'geometry_support', 'resolution'))

    def better(self, new, old):
        if old is None:
            return True
        a, b = self.metrics(new), self.metrics(old)
        # No weighted sum: extra resolution cannot compensate for depth/visibility loss.
        if any(a[k] < b[k]-.05 for k in ('depth_validity', 'depth_agreement', 'geometry_support', 'completeness')):
            return False
        return any(a[k] > b[k]+.05 for k in a)

    @staticmethod
    def anchor(instance):
        anchor = getattr(instance, 'anchor_reference', None)
        if anchor is None:
            anchor = next((r for r in instance.references if r.qualified and len(r.points_world)), None)
            instance.anchor_reference = anchor
        return anchor

    def display(self, instance):
        references = [r for r in instance.references if r.qualified]
        current = getattr(instance, 'display_reference', None)
        if any(r is current for r in references):
            return current
        best = max(references, key=self.rank, default=None)
        instance.display_reference = best
        return best

    def normalize(self, instance):
        """Deduplicate/truncate at mutation boundaries, never rescan each frame."""
        references = [r for r in instance.references if r.qualified and len(r.points_world)]
        current = getattr(instance, 'display_reference', None)
        anchor = self.anchor(instance)
        if anchor is not None and not any(r is anchor for r in references):
            references.append(anchor)
        # Protect a valid primary, then retain the fuller of redundant views.
        references.sort(key=lambda r: (r is anchor, r is current, self.rank(r)), reverse=True)
        kept = []
        for reference in references:
            if kept:
                _, redundant = self.view_distances(kept+[reference], instance.bbox.center)
                if redundant[-1, :-1].any() and reference is not current:
                    continue
            kept.append(reference)
        capacity = int(self.cfg.get('max_references', 6))
        while len(kept) > capacity:
            distance, _ = self.view_distances(kept, instance.bbox.center)
            np.fill_diagonal(distance, np.inf)
            a, b = np.unravel_index(distance.argmin(), distance.shape)
            # Delete from the most redundant pair, preserving the primary.
            drop = min((a, b), key=lambda i: (kept[i] is anchor, kept[i] is current, self.rank(kept[i])))
            kept.pop(drop)
        instance.references = kept
        self.display(instance)

    def expire(self, instance, timestamp_ns):
        pending = getattr(instance, 'pending_reference', None)
        if pending is not None and not 0 <= timestamp_ns-pending['last_ns'] <= self.settings['pending_max_gap_sec']*1e9:
            instance.pending_reference = None

    @staticmethod
    def reject(instance, reason):
        instance.pending_reference = None
        instance.reference_evidence = dict(action='rejected', reason=reason)
        return False

    def _coverage(self, old, new):
        old_points, _ = self.sample(old)
        new_points, _ = self.sample(new)
        if not len(old_points) or not len(new_points):
            return 0., 0.
        tolerance = self.cfg.get('surface_match', {}).get('distance_m', .05)
        old_coverage = float(np.isfinite(cKDTree(new_points).query(
            old_points, distance_upper_bound=tolerance)[0]).mean())
        new_coverage = float(np.isfinite(cKDTree(old_points).query(
            new_points, distance_upper_bound=tolerance)[0]).mean())
        return old_coverage, new_coverage

    def _confirmed_pending(self, instance, observation):
        ref = observation.reference
        timestamp = getattr(observation, 'timestamp_ns', ref.source_timestamp_ns)
        frame_id = getattr(observation, 'frame_id', ref.source_frame_id)
        if timestamp is None or frame_id is None:
            return False
        self.expire(instance, timestamp)
        pending = getattr(instance, 'pending_reference', None)
        box = observation.bbox_world
        if pending is not None:
            anchor = np.asarray(pending['anchor_center'])
            extent = np.asarray(pending['anchor_extent'])
            tolerance = self.cfg.get('stable_position_m', .08) + self.cfg.get(
                'stable_size_fraction', .03)*np.linalg.norm(extent)
            ratio = np.maximum(np.sort(box.extent)/np.sort(extent), np.sort(extent)/np.sort(box.extent)).max()
            _, same_view = self.view_distances([pending['reference'], ref], instance.bbox.center)
            consistent = (np.linalg.norm(box.center-anchor) <= tolerance
                          and ratio <= self.cfg.get('stable_size_ratio', 1.3)
                          and same_view[0, 1]
                          and self.similarity(ref, pending['reference']) >= self.cfg.get('match_similarity', .70))
            if not consistent:
                pending = None
        if pending is None:
            pending = dict(reference=ref, first_ns=int(timestamp), last_ns=int(timestamp),
                           last_frame_id=int(frame_id), count=1,
                           anchor_center=box.center.copy(), anchor_extent=box.extent.copy())
        elif frame_id != pending['last_frame_id'] and timestamp > pending['last_ns']:
            pending = dict(pending, reference=ref, last_ns=int(timestamp), last_frame_id=int(frame_id),
                           count=pending['count']+1)
        instance.pending_reference = pending
        return (pending['count'] >= self.cfg.get('min_support', 3)
                and (pending['last_ns']-pending['first_ns'])/1e9 >= self.cfg.get('min_support_span_sec', .5))

    def offer(self, instance, observation, *, confirmed=False, force_pending=False, geometry_refresh=False):
        """Admission, surface ownership, then information value; detection score is unused."""
        ref = observation.reference
        validation = getattr(observation, 'reference_validation', {})
        if self.metrics(ref)['depth_agreement'] < self.settings['min_depth_agreement']:
            return self.reject(instance, 'unreliable_measurement')
        if validation.get('conflict') or validation.get('depth_reliable') is False:
            return self.reject(instance, 'joint_evidence_conflict')
        if validation.get('foreign_fraction', 0.) >= self.settings['max_foreign_surface_fraction']:
            return self.reject(instance, 'neighbour_surface')
        if not observation.qualified or not ref.qualified:
            return self.reject(instance, 'unqualified_observation')
        references = instance.references
        if any(r is ref for r in references):
            return False
        if not references or not any(r.qualified for r in references):
            instance.references = [ref]
            instance.anchor_reference = ref
            instance.pending_reference = None
            instance.display_reference = ref
            instance.reference_evidence = dict(action='committed', reason='initial_reference',
                                               metrics=self.metrics(ref))
            return True
        anchor = self.anchor(instance)
        similarity = self.similarity(ref, anchor) if anchor is not None else -1.
        identity_floor = (self.cfg.get('presence_check', {}).get('reference', {}).get('new_view_similarity', .70)
                          if force_pending else self.cfg.get('match_similarity', .70))
        if similarity < identity_floor and not validation.get('identity', False):
            return self.reject(instance, 'identity_not_verified')
        box = observation.bbox_world
        subset = (np.prod(box.extent) < .5*np.prod(instance.bbox.extent)
                  and instance.bbox.inside(box.corners(), margin=.05).mean() >= .75)
        distances, same_view = self.view_distances(references+[ref], instance.bbox.center)
        slots = np.flatnonzero(same_view[-1, :-1])
        slot = int(slots[np.argmin(distances[-1, slots])]) if len(slots) else None
        baseline = references[slot] if slot is not None else self.display(instance)
        old_coverage, new_coverage = self._coverage(baseline, ref)
        if subset and old_coverage < self.settings['retain_coverage']:
            return self.reject(instance, 'partial_or_conflicting_surface')
        if slot is not None and old_coverage < self.settings['retain_coverage']:
            return self.reject(instance, 'surface_coverage_loss')
        # Compare new samples with the entire trusted gallery, not only one view.
        points, _ = self.sample(ref)
        explained = np.zeros(len(points), bool)
        tolerance = self.cfg.get('surface_match', {}).get('distance_m', .05)
        for old in references:
            if not old.qualified:
                continue
            old_points, _ = self.sample(old)
            if len(old_points):
                explained |= np.isfinite(cKDTree(old_points).query(
                    points, distance_upper_bound=tolerance)[0])
        novel_fraction = 1.-float(explained.mean()) if len(points) else 1.
        novel = novel_fraction > self.settings['max_new_surface_fraction']
        ownership_verified = validation.get('new_surface_verified', False)
        # Repetition of an unverified pending region cannot certify its ownership.
        if novel and not ownership_verified:
            self._confirmed_pending(instance, observation)
            instance.reference_evidence = dict(action='pending', reason='unverified_new_surface',
                old_coverage=old_coverage, new_coverage=new_coverage, new_surface_fraction=novel_fraction,
                metrics=self.metrics(ref))
            return False
        grows = (ownership_verified and old_coverage >= self.settings['retain_coverage']
                 and self.sample(ref)[1] > self.settings['surface_growth_ratio']*self.sample(baseline)[1])
        if slot is not None and not self.better(ref, baseline) and not grows:
            return self.reject(instance, 'no_information_improvement')
        strong = getattr(observation, 'association_method', None) == 'current_mask'
        needs_confirmation = novel or force_pending or (not confirmed and (slot is None or not strong))
        if needs_confirmation and not self._confirmed_pending(instance, observation):
            instance.reference_evidence = dict(action='pending', reason='temporal_confirmation',
                count=(instance.pending_reference or {}).get('count', 0),
                old_coverage=old_coverage, new_surface_fraction=novel_fraction)
            return False
        instance.pending_reference = None
        # The first temporally registered reference remains an immutable anchor.
        # A better same-view reference may coexist with it; capacity=1 keeps it.
        if slot is not None and references[slot] is anchor:
            if int(self.cfg.get('max_references', 6)) <= 1:
                return self.reject(instance, 'anchor_protected')
            references.append(ref)
        elif slot is not None:
            references[slot] = ref
        else:
            references.append(ref)
        if self.better(ref, self.display(instance)) or grows:
            instance.display_reference = ref
        self.normalize(instance)
        admitted = any(old is ref for old in instance.references)
        instance.reference_evidence = dict(action='committed' if admitted else 'discarded',
            reason='same_view_replacement' if slot is not None else 'complementary_view',
            old_coverage=old_coverage, new_coverage=new_coverage,
            new_surface_fraction=novel_fraction, metrics=self.metrics(ref))
        return admitted
