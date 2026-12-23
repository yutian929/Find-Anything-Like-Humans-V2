"""Build sparse or native-resolution station/yaw candidates on a safe grid."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
from contextlib import ExitStack
import multiprocessing
from threadpoolctl import threadpool_limits
from dataclasses import dataclass, field
import math
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .observation_region import camera_poses
from .observation_model import PointCamera, BoxObserver, REASONS, validate_objects

@dataclass(frozen=True)
class Station:
    index: int
    region_id: int
    cell: tuple[int, int]
    position: tuple[float, float]


@dataclass
class CandidateResult:
    station_indices: list[int]
    yaws: list[float]
    supports: dict[int, dict[int, set[str]]]
    stats: dict
    scores: dict[int, dict[int, dict[str, float]]] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


def yaw_grid(step_deg: float | None = None) -> list[float]:
    step_deg = 30.0 if step_deg is None else step_deg
    if isinstance(step_deg, bool) or not isinstance(step_deg, (int, float)) or not math.isfinite(step_deg) or not 0 < step_deg <= 360:
        raise ValueError("yaw step must be in (0, 360] degrees")
    return np.deg2rad(np.arange(0.0, 360.0, step_deg)).tolist()


def stations_from_regions(safe_regions: dict) -> list[Station]:
    """One candidate per safe cell, ordered by region ID, row, then column.

    Indices provide deterministic selection ties; they are not a visit order.
    """
    grid = safe_regions["grid"]
    height, resolution = grid["height"], grid["resolution"]
    origin = grid["origin"]
    stations = []
    for region in sorted(safe_regions["regions"], key=lambda region: region["id"]):
        for row, col in sorted(region["cells"]):
            position = (origin[0] + (col+0.5)*resolution,
                        origin[1] + (height-row-0.5)*resolution)
            stations.append(Station(len(stations), region["id"], (row, col), position))
    return stations


def object_disks(objects, camera):
    """XY superset for each optical-centre distance gate, including mount offset."""
    for obj in objects:
        x, y, z = obj["position"]
        dz = z - camera.offset[2]
        # Match the inclusive tolerance of the final distance gate.
        outer = camera.max_distance + 1e-9
        if abs(dz) > outer:
            yield x, y, -1.
        else:
            yield x, y, math.sqrt(max(0., outer**2 - dz**2)) + camera.offset_xy_norm + 1e-7


def enclosed_boxes(observer):
    """A ray cannot reach a strictly enclosed solid before its containing solid.

    Leave all boxes in the scene (also as occluders) and coverage denominator.
    The margin exceeds the ray entry tie tolerance. Touching faces do not count.
    """
    if observer is None or observer.ray_backend == 'open3d':
        return {}
    lo, hi = observer.lower, observer.upper
    result = {}
    for i in range(len(lo)):
        inside = np.all((lo[i] > lo + 1e-5) & (hi[i] < hi - 1e-5), axis=1)
        if inside.any():
            result[i] = observer.ids[int(inside.argmax())]
    return result


def _frustum_indices(observer, index, positions, yaws):
    """Conservative AABB/frustum test, sharing one rotation per yaw.

    Each plane has to contain at least one corner. Reject a box crossing
    the camera plane, as in the final projection. Keep boundary slack.
    """
    cam = observer.camera
    center = (observer.lower[index] + observer.upper[index]) / 2
    half = (observer.upper[index] - observer.lower[index]) / 2
    offsets, rot = camera_poses(cam, np.zeros((len(yaws), 2)), yaws)
    delta = center - offsets
    x = delta[:, 0] - positions[:, :1]
    y = delta[:, 1] - positions[:, 1:]
    z = delta[:, 2]
    mask = x*x + y*y + z*z <= (cam.max_distance + 1e-8)**2
    for plane, sign in [((0, 0, 1), -1), ((cam.fx, 0, cam.cx), 1),
                        ((-cam.fx, 0, cam.width-cam.cx), 1), ((0, cam.fy, cam.cy), 1),
                        ((0, -cam.fy, cam.height-cam.cy), 1)]:
        normal = rot @ plane
        extent = np.abs(normal) @ half
        mask &= x*normal[:, 0] + y*normal[:, 1] + (z*normal[:, 2] + sign*extent) >= -1e-7
    return np.flatnonzero(mask)


def _evaluate_target(job, *, context=None):
    """One target, just its nearby station IDs and XY values, no global index."""
    objects, camera, yaws, observer = _process_context if context is None else context
    i, ids, positions = job
    obj = objects[i]
    ny = len(yaws)
    chunk = max(1, 65536 // ny)
    stats, reasons = Counter(), Counter()
    actions, best, best_key = [], None, None
    near_misses = {}
    max_frame_area = 0.
    for start in range(0, len(ids), chunk):
        base = np.repeat(positions[start:start+chunk], ny, axis=0)
        headings = np.tile(yaws, len(base) // ny)
        if observer is None:
            idx = np.flatnonzero(camera.visible(base, headings, obj['position']))
            stats['evaluated_object_pose_pairs'] += len(base)
            scores = np.ones(len(idx))
        else:
            valid = _frustum_indices(observer, i, positions[start:start+chunk], yaws)
            stats['region_pose_tests'] += len(base)
            stats['region_rejected_pose_pairs'] += len(base) - len(valid)
            if not len(valid):
                continue
            metrics = observer.evaluate_arrays(i, base[valid], headings[valid], candidate_only=True)
            stats['evaluated_object_pose_pairs'] += len(valid)
            stats['boundary_rechecks'] += int((metrics['sample_grid'] > observer.settings.refinement_grid).sum())
            stats['occlusion_skipped_pose_pairs'] += int(np.isnan(metrics['observation_score']).sum())
            reasons.update({REASONS[r]: int(n) for r, n in enumerate(np.bincount(metrics['reason'])) if n})
            good = np.flatnonzero(metrics['qualified'])
            idx = valid[good]
            scores = metrics['observation_score'][good]
            if not len(good):
                # Use existing clipped areas to locate small targets just below
                # the pixel gate, even when their occlusion test was skipped.
                framed = metrics['projected_pixels'] * metrics['in_frame_fraction']
                max_frame_area = max(max_frame_area, float(framed.max()))
                fraction = framed / observer.settings.min_visible_pixels
                plausible = np.flatnonzero((fraction > .60) & (fraction < 1.30))
                for j in plausible[np.argsort(-fraction[plausible])[:24]]:
                    si = int(ids[start + valid[j] // ny])
                    near_misses[si] = max(near_misses.get(si, 0.), float(fraction[j]))
            # Never trace rejected rays a second time just to explain a failure.
            score = np.nan_to_num(metrics['observation_score'], nan=-1.)
            pixels = np.nan_to_num(metrics['visible_pixels'], nan=-1.)
            framed = metrics['projected_pixels'] * metrics['in_frame_fraction']
            rank = np.lexsort((-valid, -metrics['center_distance_m'], framed, pixels, score,
                               metrics['projectable'], metrics['qualified']))
            j = rank[-1]
            k = (bool(metrics['qualified'][j]), bool(metrics['projectable'][j]), float(score[j]), float(pixels[j]),
                 -float(metrics['center_distance_m'][j]))
            if best_key is None or k > best_key:
                best_key = k
                t = valid[j]
                best = dict(station_index=int(ids[start + t // ny]), position=base[t].tolist(),
                            yaw_rad=float(headings[t]), metrics=metrics.record(j))
        rows, cols = np.divmod(idx, ny)
        actions.extend(zip(ids[start + rows].tolist(), cols.tolist(), scores.tolist()))
    if not actions and best is not None and near_misses:
        best['max_framed_pixels'] = max_frame_area
        best['near_pixel_gate'] = sorted(near_misses, key=near_misses.get, reverse=True)[:12]
    return i, actions, best, stats, reasons


_process_context = None
_process_blas_limit = None


def _init_worker(objects, camera, yaws, backend, confirmation_grid):
    global _process_context, _process_blas_limit
    _process_blas_limit = threadpool_limits(limits=1, user_api='blas')
    observer = BoxObserver(camera, objects, ray_backend=backend, ray_threads=1, confirmation_grid=confirmation_grid) if objects and 'aabb' in objects[0] else None
    _process_context = objects, camera, yaws, observer


def _coarse_and_groups(stations, step):
    """Keep an actual safe cell in every occupied block of each connected region."""
    groups = defaultdict(list)
    for station in stations:
        r, c = station.cell
        groups[(station.region_id, r // step, c // step)].append(station)
    def key(s):
        r, c = s.cell
        return ((r % step - (step-1)/2)**2 + (c % step - (step-1)/2)**2, s.index)
    return {min(block, key=key).index: [s.index for s in block] for block in groups.values()}


def generate_candidates(stations: list[Station], objects: list[dict], camera: PointCamera, *,
                        yaw_step_deg: float | None = None, station_indices: list[int] | None = None,
                        ray_backend: str = 'numpy', workers: int = 1,
                        executor: str = 'processes', spacing_cells: int = 1, confirmation_grid=None) -> CandidateResult:
    """Query a single spatial index and reuse the same workers across both passes."""
    from .anchor_selector import select_anchors_greedy

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('observation workers must be a positive integer')
    if executor not in ('threads', 'processes'):
        raise ValueError('observation executor must be threads or processes')
    if type(spacing_cells) is not int or spacing_cells < 1:
        raise ValueError('spacing_cells must be a positive integer')
    started = perf_counter()
    objects = validate_objects(objects)
    yaws = yaw_grid(yaw_step_deg)
    by_id = {s.index: s for s in stations}
    if len(by_id) != len(stations):
        raise ValueError("Station indices must be unique")
    selected = list(by_id) if station_indices is None else list(station_indices)
    if len(set(selected)) != len(selected) or not set(selected) <= by_id.keys():
        raise ValueError("Invalid or duplicate selected station index")
    subset = [by_id[k] for k in selected]
    positions = np.array([s.position for s in subset], dtype=float).reshape(-1, 2)
    ids = np.asarray(selected, dtype=np.int64)
    tree = cKDTree(positions)
    observer = BoxObserver(camera, objects, ray_backend=ray_backend, ray_threads=1, confirmation_grid=confirmation_grid) if objects and 'aabb' in objects[0] else None
    enclosed = enclosed_boxes(observer)
    groups = _coarse_and_groups(subset, spacing_cells) if spacing_cells > 1 else None
    counts, reasons = Counter(), Counter()
    result = CandidateResult([], yaws, {}, {})
    neighbours = {}
    for i, (x, y, radius) in enumerate(object_disks(objects, camera)):
        oid = objects[i]['id']
        if i in enclosed:
            result.diagnostics[oid] = dict(reason='enclosed_by_aabb', occluder_id=enclosed[i])
            continue
        near = tree.query_ball_point([x, y], radius, return_sorted=True) if radius >= 0 else []
        if near:
            neighbours[i] = np.asarray(near, dtype=np.intp)
        else:
            result.diagnostics[oid] = dict(reason='out_of_range')
    actual = min(workers, len(neighbours)) or 1
    context = (objects, camera, np.asarray(yaws), observer)
    evaluated = set()

    def jobs(which):
        mask = np.fromiter((k in which for k in selected), dtype=bool, count=len(selected))
        for i, rows in neighbours.items():
            active = rows[mask[rows]]
            if len(active):
                counts['screened_station_object_pairs'] += len(active)
                yield i, ids[active], positions[active]

    def diagnostic_key(row):
        m = row.get('metrics', {})
        return (bool(m.get('qualified')), m.get('observation_score') or 0.,
                m.get('visible_pixels') or 0., -m.get('center_distance_m', math.inf))

    def run_pass(which):
        evaluated.update(which)
        # Stream reductions in object order. Workers only return qualified actions and a compact summary.
        for i, actions, best, stats, why in mapper(evaluate, jobs(which)):
            counts.update(stats)
            reasons.update(why)
            oid = objects[i]['id']
            if best and diagnostic_key(best) > diagnostic_key(result.diagnostics.get(oid, {})):
                result.diagnostics[oid] = best
            for si, yi, score in actions:
                result.supports.setdefault(si, {}).setdefault(yi, set()).add(oid)
                if observer:
                    result.scores.setdefault(si, {}).setdefault(yi, {})[oid] = score

    with ExitStack() as stack:
        mapper = map
        evaluate = partial(_evaluate_target, context=context)
        if actual > 1 and executor == 'processes':
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=actual,
                mp_context=multiprocessing.get_context('spawn'), initializer=_init_worker,
                initargs=(objects, camera, context[2], ray_backend, confirmation_grid)))
            mapper, evaluate = pool.map, _evaluate_target
        elif actual > 1:
            stack.enter_context(threadpool_limits(limits=1, user_api='blas'))
            mapper = stack.enter_context(ThreadPoolExecutor(max_workers=actual)).map
        coarse = set(groups) if groups is not None else set(selected)
        run_pass(coarse)
        coarse_seconds = perf_counter() - started
        coarse_coverage = len({o for ds in result.supports.values() for obs in ds.values() for o in obs})
        if groups and len(groups) < len(selected):
            initial = select_anchors_greedy(result, stations, [o['id'] for o in objects])
            # Refine the immediate neighbourhood of greedy winners. For
            # misses, probe only that target locally first, then evaluate
            # successful positions against *all* nearby targets for selection.
            extra = set()
            for a in initial['anchors']:
                si = a['station_index']
                r, c = by_id[si].cell
                for k in groups[si]:
                    u, v = by_id[k].cell
                    if abs(r-u) + abs(c-v) == 1:
                        extra.add(k)
            uncovered = set(initial['uncovered_object_ids'])

            def probes():
                for i in neighbours:
                    oid = objects[i]['id']
                    if oid not in uncovered:
                        continue
                    best = result.diagnostics.get(oid, {})
                    seeds = set(best.get('near_pixel_gate', []))
                    if (best.get('metrics', {}).get('visible_pixels') or 0) > 0:
                        seeds.add(best['station_index'])
                    gate = observer.settings.min_visible_pixels if observer else 0.
                    if seeds and .8 * gate <= best.get('max_framed_pixels', 0.) < gate:
                        # Near-threshold tiny silhouettes can fit at just one grid phase.
                        # Search that object's local disk only, keeping all other jobs sparse.
                        local = sorted(set(ids[neighbours[i]].tolist()) - coarse)
                    else:
                        local = sorted({k for si in seeds for k in groups[si]} - coarse)
                    if local:
                        counts['refinement_probe_pairs'] += len(local)
                        yield i, np.asarray(local), np.asarray([by_id[k].position for k in local])
            for i, actions, _, stats, _ in mapper(evaluate, probes()):
                counts['refinement_probe_pose_tests'] += stats['region_pose_tests']
                counts['refinement_probe_exact_tests'] += stats['evaluated_object_pose_pairs']
                if actions:
                    extra.update(k for k, _, _ in actions)
            if extra:
                run_pass(extra)

    for i in neighbours:
        result.diagnostics.setdefault(objects[i]['id'], dict(reason='no_projectable_candidate'))
    elapsed = perf_counter() - started
    result.station_indices = [k for k in selected if k in evaluated]
    result.stats = dict(elapsed_s=elapsed, generation_seconds=elapsed, coarse_seconds=coarse_seconds,
        refinement_seconds=elapsed-coarse_seconds, coarse_covered_count=coarse_coverage,
        coarse_stations=len(coarse), refined_stations=len(evaluated)-len(coarse),
        enclosed_object_count=len(enclosed), diagnostic_recomputed_pose_pairs=0,
        candidate_workers=actual, candidate_executor=executor if actual > 1 else 'serial',
        total_station_object_pairs=len(evaluated)*len(objects), station_count=len(evaluated),
        yaw_count=len(yaws), object_count=len(objects), observation_reasons=dict(reasons),
        scope='all yaws at each evaluated safe station', spacing_cells=spacing_cells,
        observation_model='aabb_weighted_region' if observer else 'legacy_point')
    for key in ('boundary_rechecks', 'refinement_probe_pairs', 'refinement_probe_pose_tests', 'refinement_probe_exact_tests',
                'evaluated_object_pose_pairs', 'region_pose_tests', 'region_rejected_pose_pairs',
                'occlusion_skipped_pose_pairs', 'screened_station_object_pairs'):
        result.stats[key] = counts[key]
    if not observer:
        result.stats.update(evaluated_point_pose_pairs=counts['evaluated_object_pose_pairs'],
                            exact_point_pose_tests=counts['evaluated_object_pose_pairs'])
    return result


def object_heatmaps(candidates, object_ids):
    """Sparse per-object maxima: [station, score, yaw, integer_vote_units].

    Keep full precision in exports. Aggregate voting/heatmaps round each object's
    station contribution to micro-units identically to the greedy baseline.
    """
    maps = {identifier: [] for identifier in object_ids}
    for station, directions in sorted(candidates.supports.items()):
        best = {}
        for yaw, objects in sorted(directions.items()):
            for obj in objects:
                score = candidates.scores.get(station, {}).get(yaw, {}).get(obj, 1.0)
                if obj not in best or score > best[obj][0]:
                    best[obj] = (score, yaw)
        for obj, (score, yaw) in best.items():
            maps[obj].append([station, score, yaw, round(1_000_000*score)])
    return maps
