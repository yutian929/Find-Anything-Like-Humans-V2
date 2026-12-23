"""Offline anchor selection and verification for one map snapshot."""
import logging
import math
from time import perf_counter

from falhv2.capabilities.anchor_planning import anchor_verification as verification
from falhv2.capabilities.anchor_planning.regions_extractor import plan as find_safe_regions
from falhv2.capabilities.anchor_planning.observation_model import PointCamera, BoxObserver, validate_objects, default_ray_backend
from falhv2.capabilities.anchor_planning.anchor_candidates import stations_from_regions, yaw_grid, generate_candidates, object_disks
from falhv2.capabilities.anchor_planning.anchor_selector import select_anchors

LOGGER = logging.getLogger(__name__)


def planning_audit(config):
    return verification.audit_parameters(
        sample_grid=config.AUDIT_SAMPLE_GRID, max_retries=config.MAX_AUDIT_RETRIES,
        same_cost_time_limit_s=config.SAME_COST_REPAIR_TIME_LIMIT_S)


def plan(scene, robot_config, camera_config, *, yaw_step_deg=None, selection_time_limit_s=None,
         station_spacing_m=0.25, ray_backend=None, observation_workers=None, observation_executor=None, project_config):
    """Select object-driven anchors directly from safe regions; no route is built.

    Targets are world-frame 3D centers; base positions are (x, y, 0).
    A station may take multiple yaw-directed photos. AABB coverage uses clipped
    framing, sampled occlusion/pixels and radial score; point maps use legacy FOV/range.
    """
    cfg = project_config
    yaw_step_deg = cfg.YAW_STEP_DEG if yaw_step_deg is None else yaw_step_deg
    selection_time_limit_s = cfg.SELECTION_TIME_LIMIT_S if selection_time_limit_s is None else selection_time_limit_s
    audit_parameters = planning_audit(cfg)
    observation_workers = cfg.OBSERVATION_WORKERS if observation_workers is None else observation_workers
    observation_executor = cfg.OBSERVATION_EXECUTOR if observation_executor is None else observation_executor
    if isinstance(observation_workers, bool) or not isinstance(observation_workers, int) or observation_workers < 1:
        raise ValueError('observation workers must be a positive integer')
    if observation_executor not in ('threads', 'processes'):
        raise ValueError('observation executor must be threads or processes')
    if ray_backend is None:
        ray_backend = default_ray_backend()
    if ray_backend not in ('numpy', 'open3d', 'native'):
        raise ValueError('ray_backend must be numpy, native or open3d')
    if (type(station_spacing_m) not in (int, float) or not math.isfinite(station_spacing_m)
            or station_spacing_m < 0):
        raise ValueError('station_spacing_m must be finite and nonnegative')
    if selection_time_limit_s is not None and (isinstance(selection_time_limit_s, bool)
            or not isinstance(selection_time_limit_s, (int, float))
            or not math.isfinite(selection_time_limit_s) or selection_time_limit_s <= 0):
        raise ValueError('selection time limit must be finite and positive')
    objects = validate_objects(scene.get("objects", []))
    camera = PointCamera(camera_config)
    yaw_grid(yaw_step_deg)
    started = perf_counter()
    LOGGER.info('1/5 提取安全区域与候选站位')
    total_start = started
    disks = [d for d in object_disks(objects, camera) if d[2] >= 0]
    regions = find_safe_regions(scene, robot_config, station_disks=disks)
    spacing = max(1, round(station_spacing_m / regions['grid']['resolution']))
    stations = stations_from_regions(regions)
    preprocessing = perf_counter() - started
    LOGGER.info('2/5 计算观察候选：%d 个站位、%d 个目标', len(stations), len(objects))
    candidates = generate_candidates(stations, objects, camera, yaw_step_deg=yaw_step_deg,
                                     ray_backend=ray_backend, workers=observation_workers,
                                     executor=observation_executor, spacing_cells=spacing,
                                     confirmation_grid=audit_parameters['sample_grid'])
    evaluated = set(candidates.station_indices)
    stations = [s for s in stations if s.index in evaluated]
    started = perf_counter()
    LOGGER.info('3/5 加权基线与两阶段整数优化')
    selected = select_anchors(candidates, stations, [o['id'] for o in objects],
                              time_limit_s=selection_time_limit_s)
    optimization_time = perf_counter() - started
    LOGGER.info('4/5 复核最终观察，必要时重选')
    # Float32 Open3D candidates are verified with the Float64 NumPy reference.
    verification_backend = 'native' if ray_backend == 'native' else 'numpy'
    observer = None
    if objects and 'aabb' in objects[0]:
        observer = BoxObserver(camera, objects, ray_backend=verification_backend,
                               confirmation_grid=audit_parameters['sample_grid'])
        selected = verification.refine_after_audit(selected, candidates, stations, objects, observer,
                                                   selection_time_limit_s, parameters=audit_parameters)
    LOGGER.info('5/5 核对覆盖并移除复核未通过的观察')
    selected = verification.verify_plan(selected, objects, camera, observer, sample_grid=audit_parameters["sample_grid"])
    selected = verification.retain_confirmed_supports(selected, objects)
    selection = perf_counter() - started
    audit = selected['optimization'].get('high_density_verification', {}).get('final')
    result = {
        'audit_summary': ({'status': audit['status'], 'sample_grid': audit['sample_grid'],
                           'covered': len(audit['covered_object_ids']),
                           'uncovered': len(audit['uncovered_object_ids'])} if audit else None),
        'schema_version': 5, 'method': 'object_driven_lexicographic',
        'candidate_scope': ('range_pruned_full_resolution' if spacing == 1 else 'coarse_grid_plus_local_refinement'),
        'station_order': 'region_id_row_column',
        'scene_name': scene.get('name', 'unnamed'),
        'observation_model': 'aabb_weighted_region' if observer else 'legacy_point',
        'observation_scope': ('Solid AABBs; clipped projected framing, sampled occlusion and visible pixel area; mount-aware radial weight; recognition not evaluated'
                              if observer else '3D point centers; FOV and Euclidean distance; occlusion and appearance not evaluated'),
        'observation_settings': observer.settings.to_dict() if observer else None,
        'object_diagnostics': candidates.diagnostics,
        'selection_rule': 'max_coverage_then_min_anchor_count_then_photo_count',
        'score_definition': (f'radial_weight_{observer.settings.radial_inner_weight:g}_to_{observer.settings.radial_outer_weight:g}_times_visible_fraction'
                             if observer else 'legacy_unit_votes'),
        'region_definition': ('per_bearing_and_yaw_optical_center_distance_and_AABB_frustum_overlap_envelope'
                              if observer else 'legacy_point_no_radial_weight'),
        'uncovered_diagnosis_scope': 'No support in the evaluated discrete station/yaw pool; not continuous-space infeasibility',
        'configuration': {'robot': robot_config, 'camera': camera.config, 'yaw_step_deg': yaw_step_deg,
                          'selection_time_limit_s': selection_time_limit_s, 'audit': audit_parameters,
                          'candidate_ray_backend': ray_backend if observer else None,
                          'verification_ray_backend': verification_backend if observer else None,
                          'station_spacing_m': station_spacing_m,
                          'observation_workers': observation_workers,
                          'observation_executor': observation_executor},
        'statistics': {'ray_backend': verification_backend if observer else None,
                       'safe_regions_and_station_seconds': preprocessing, 'selection_seconds': selection,
                       'region_count': len(regions['regions']),
                       'safe_station_count': regions['statistics']['traversable_cells'],
                       'range_station_count': regions['statistics']['station_pool_cells'],
                       'optimization_seconds': optimization_time, 'verification_seconds': selection-optimization_time,
                       'total_planning_seconds': perf_counter()-total_start,
                       **candidates.stats},
        **selected,
    }
    return result, regions, stations, candidates
