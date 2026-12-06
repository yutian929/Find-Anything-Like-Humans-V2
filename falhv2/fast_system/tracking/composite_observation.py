"""Reject grouped observations already explained by several registered surfaces."""
import weakref

import numpy as np


class CompositeObservationGuard:
    def __init__(self, settings):
        if not isinstance(settings, dict):
            raise ValueError('instance_tracking.composite_observation_guard must be a mapping')
        self.settings = dict(enabled=True, distance_m=.05, min_distance_m=.02, distance_size_fraction=.50,
                             min_reference_coverage=.50, max_new_surface_fraction=.10,
                             min_instances=2, min_contribution_fraction=.10,
                             min_points=20, min_contribution_points=8)
        self.settings.update(settings)
        self._bounds_cache = {}
        if not isinstance(self.settings['enabled'], bool):
            raise ValueError('composite_observation_guard.enabled must be boolean')
        for name in ('min_instances', 'min_points', 'min_contribution_points'):
            value = self.settings[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < (2 if name == 'min_instances' else 1):
                raise ValueError(f'composite_observation_guard.{name} is invalid')
        distance_names = ('distance_m', 'min_distance_m')
        for name in (*distance_names, 'distance_size_fraction', 'min_reference_coverage',
                     'max_new_surface_fraction', 'min_contribution_fraction'):
            value = self.settings[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)
                    or value < 0 or (name not in distance_names and value > 1)
                    or (name != 'max_new_surface_fraction' and value == 0)):
                raise ValueError(f'composite_observation_guard.{name} is invalid')
        if self.settings['min_distance_m'] > self.settings['distance_m']:
            raise ValueError('composite_observation_guard.min_distance_m must not exceed distance_m')

    def _observation_distance(self, observation):
        middle_extent = float(np.sort(observation.bbox_world.extent)[1])
        return min(self.settings['distance_m'], max(self.settings['min_distance_m'],
                   self.settings['distance_size_fraction']*middle_extent))

    def _bounds(self, reference, points):
        key = id(reference)
        cache = self._bounds_cache
        previous = cache.get(key)
        if previous is not None and previous[0]() is reference and previous[1]() is points:
            return previous[2]
        bounds = (points.min(0).astype(np.float64), points.max(0).astype(np.float64)) if len(points) else None

        def collected(dead, key=key, cache=cache):
            entry = cache.get(key)
            if entry is not None and (entry[0] is dead or entry[1] is dead):
                cache.pop(key, None)

        cache[key] = weakref.ref(reference, collected), weakref.ref(points, collected), bounds
        return bounds

    def check(self, observation, instances, checks, surface, cache):
        return self.check_many([observation], instances, checks, surface, cache)[0]

    def check_many(self, observations, instances, checks, surface, cache, *, sample=None):
        """Share geometry preparation across all observations in one frame.

        Exact AABB rejection only removes points which cannot have a neighbour
        within the configured distance. Final distances still use the same trees.
        """
        cfg = self.settings
        empty = lambda: (False, dict(reason='insufficient_existing_surfaces', contributors=[]))
        if not cfg['enabled']:
            return [empty() for _ in observations]
        usable = [g for g in instances if g.position_state != 'absent'
                  and (checks.get(g.global_id) is None or checks[g.global_id].decision != 'negative')]
        if len(usable) < cfg['min_instances']:
            return [empty() for _ in observations]
        centers = np.asarray([g.bbox.center for g in usable])
        sizes = np.asarray([np.linalg.norm(g.bbox.extent) for g in usable])
        prepared = {}

        def prepare(reference):
            key = id(reference)
            if key not in prepared:
                points = sample(reference) if sample is not None else surface(reference, cache)[0]
                bounds = self._bounds(reference, points)
                prepared[key] = points, bounds
            return prepared[key]

        results = []
        for observation in observations:
            evidence = dict(reason='insufficient_existing_surfaces', contributors=[])
            if not observation.qualified:
                results.append((False, evidence))
                continue
            distance = self._observation_distance(observation)
            # Vectorized broad phase replaces three scalar norms per pair.
            reach = .5*(np.linalg.norm(observation.bbox_world.extent)+sizes)+distance
            candidates = np.flatnonzero(np.linalg.norm(centers-observation.bbox_world.center, axis=1) <= reach)
            results.append(self._check_surfaces(observation, usable, candidates, prepare, surface, cache, distance))
        return results

    def _check_surfaces(self, observation, instances, candidates, prepare, surface, cache, distance):
        cfg = self.settings
        points, bounds = prepare(observation.reference)
        count = len(points)
        if count < cfg['min_points']:
            return False, dict(reason='insufficient_existing_surfaces', contributors=[])
        # Expand conservative bounds very slightly; exact tree queries still
        # decide membership, including the original distance boundary semantics.
        low, high = bounds[0]-distance-1e-7, bounds[1]+distance+1e-7
        details, tasks, possible = {}, [], []
        for index in candidates:
            instance = instances[index]
            instance_possible = np.zeros(count, dtype=bool)
            instance_tasks = []
            for reference in instance.references:
                if not reference.qualified:
                    continue
                old_points, old_bounds = prepare(reference)
                if len(old_points) < cfg['min_contribution_points']:
                    continue
                if np.any(old_bounds[0] > high) or np.any(old_bounds[1] < low):
                    continue
                reverse_mask = ((old_points[:, 0] >= low[0]) & (old_points[:, 0] <= high[0])
                              & (old_points[:, 1] >= low[1]) & (old_points[:, 1] <= high[1])
                              & (old_points[:, 2] >= low[2]) & (old_points[:, 2] <= high[2]))
                reverse_upper = int(reverse_mask.sum())
                if (reverse_upper < cfg['min_contribution_points']
                        or reverse_upper/len(old_points) < cfg['min_reference_coverage']):
                    continue
                forward_low, forward_high = old_bounds[0]-distance-1e-7, old_bounds[1]+distance+1e-7
                forward_mask = ((points[:, 0] >= forward_low[0]) & (points[:, 0] <= forward_high[0])
                              & (points[:, 1] >= forward_low[1]) & (points[:, 1] <= forward_high[1])
                              & (points[:, 2] >= forward_low[2]) & (points[:, 2] <= forward_high[2]))
                if not forward_mask.any():
                    continue
                instance_possible |= forward_mask
                instance_tasks.append((reference, old_points, reverse_mask, np.flatnonzero(forward_mask)))
            tasks.append((instance.global_id, instance_tasks))
            potential_count = int(instance_possible.sum())
            if potential_count >= cfg['min_contribution_points'] and potential_count/count >= cfg['min_contribution_fraction']:
                possible.append(instance_possible)
        # Bounds only overestimate coverage. A failed upper bound proves that
        # exact nearest-neighbour queries cannot satisfy the original rule.
        upper = np.logical_or.reduce(possible) if possible else np.zeros(count, dtype=bool)
        coverage_upper = float(upper.mean())
        if (len(possible) < cfg['min_instances']
                or coverage_upper < 1.-cfg['max_new_surface_fraction']-1e-9):
            return False, dict(reason='insufficient_surface_coverage_upper_bound', contributors=[],
                sampled_points=count, distance_m=distance, possible_instances=len(possible),
                union_coverage_upper_bound=coverage_upper,
                new_surface_fraction_lower_bound=1.-coverage_upper, thresholds=cfg.copy())
        observation_tree = None
        owner = np.full(count, -1, dtype=np.int64)
        nearest = np.full(count, np.inf)
        for gid, references in tasks:
            best_reverse = 0.
            for reference, old_points, reverse_mask, indices in references:
                if observation_tree is None:
                    _, observation_tree = surface(observation.reference, cache)
                reverse = np.isfinite(observation_tree.query(old_points[reverse_mask], distance_upper_bound=distance)[0])
                reverse_count = int(reverse.sum())
                reverse_fraction = reverse_count/len(old_points)
                if (reverse_count < cfg['min_contribution_points']
                        or reverse_fraction < cfg['min_reference_coverage']):
                    continue
                best_reverse = max(best_reverse, reverse_fraction)
                _, old_tree = surface(reference, cache)
                distances = old_tree.query(points[indices], distance_upper_bound=distance)[0]
                improved = distances < nearest[indices]
                selected = indices[improved]
                nearest[selected] = distances[improved]
                owner[selected] = gid
            details[gid] = best_reverse
        # Strictly closer updates preserve instance-order tie breaking. Duplicate
        # galleries therefore cannot receive two votes for the same sample.
        contributors = []
        for gid in np.unique(owner[owner >= 0]):
            contribution = int((owner == gid).sum())
            if (contribution >= cfg['min_contribution_points']
                    and contribution/count >= cfg['min_contribution_fraction']):
                contributors.append(dict(global_id=int(gid), points=contribution,
                    fraction=contribution/count, reference_coverage=details[int(gid)]))
        covered = sum(item['points'] for item in contributors)
        novel = (count-covered)/count
        blocked = len(contributors) >= cfg['min_instances'] and novel <= cfg['max_new_surface_fraction']+1e-9
        evidence = dict(reason='existing_instance_surface_union' if blocked else 'new_or_independent_surface',
            contributors=contributors, sampled_points=count, distance_m=distance, covered_points=covered,
            union_coverage=covered/count, new_surface_fraction=novel, thresholds=cfg.copy())
        return blocked, evidence
