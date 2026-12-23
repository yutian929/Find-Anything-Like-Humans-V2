"""Regression tests for sparse planning and side-effect free previews."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from falhv2.capabilities.anchor_planning.anchor_candidates import (
    CandidateResult, Station, generate_candidates, stations_from_regions, yaw_grid,
)
from falhv2.capabilities.anchor_planning.anchor_selector import select_anchors
from falhv2.capabilities.anchor_planning.anchor_verification import retain_confirmed_supports
from falhv2.capabilities.anchor_planning.observation_model import (
    BoxObserver, PointCamera, default_ray_backend,
)
from falhv2.capabilities.anchor_planning.regions_extractor import (
    GridMap, Robot, distance_field, plan as safe_regions, safe_centers,
)
from falhv2.capabilities.anchor_planning.planning import plan
from falhv2.capabilities.anchor_planning.service import _make_planner_namespace, plan_anchors_from_live
from falhv2.capabilities.cli import main
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.models import GridData


def box(oid, xyz, half):
    lo, hi = np.array(xyz) - half, np.array(xyz) + half
    return dict(id=oid, position=xyz, aabb=dict(min=lo.tolist(), max=hi.tolist()))


class AnchorPlanningTests(unittest.TestCase):
    def setUp(self):
        self.grid = GridData.from_ros_occupancy_grid([0]*26*22, 26, 22, .1, -1.3, -1.1, map_id='mock')
        self.client = MockRobotAdapter({'grid': asdict(self.grid)})
        self.robot = self.client.get_robot_spec()
        self.cam = self.client.get_camera_calibration()
        self.cam['mount'].update(position_in_base_m=[.11, -.04, 1.1], pitch_deg=10., roll_deg=3., yaw_deg=-4.)
        self.camera = PointCamera(self.cam)
        self.objects = [box('box', [.75, .0, .9], .15), box('nested', [.75, .0, .9], .08),
                        box('left', [-.7, -.05, .92], .13)]
        self.config = _make_planner_namespace(dict(observation_workers=1))

    def test_morphology_matches_exact_distances_including_edges_and_unknowns(self):
        rng = np.random.default_rng(9)
        for resolution in (.05, .1, .25, .5):
            rows = tuple(''.join(row) for row in rng.choice(list('.#?'), (45, 49), p=[.985,.01,.005]))
            grid = GridMap(rows, resolution, (0., 0.))
            blocked, distance = distance_field(grid)
            for robot in [Robot(.3, .4, 0.), Robot(.512, .65, .08), Robot(.5, .1, 0.)]:
                np.testing.assert_array_equal(safe_centers(grid, robot),
                                             (~blocked) & (distance + 1e-10 >= robot.clearance_m))

    def test_preview_never_opens_store_or_replaces_exports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            snapshot = root / 'snapshot.db'
            snapshot.write_bytes(b'keep manual plan')
            live = root / 'anchor_plan' / 'anchor_plan.json'
            live.parent.mkdir()
            live.write_text('prior plan')
            with patch('falhv2.capabilities.anchor_planning.service.SnapshotMapStore') as store:
                result = plan_anchors_from_live(root/'absent.db', snapshot_db_path=snapshot, output_dir=root,
                    robot_config=self.robot, camera_config=self.cam, robot_client=self.client, dry_run=True)
                store.assert_not_called()
            self.assertFalse(result['published'])
            self.assertIsNone(result['plan_revision'])
            self.assertIsNone(result['coverage_fraction'])
            self.assertEqual(result['status'], 'empty_targets')
            self.assertTrue((root/'anchor_plan_preview'/'anchor_plan.html').is_file())
            self.assertEqual(snapshot.read_bytes(), b'keep manual plan')
            self.assertEqual(live.read_text(), 'prior plan')
            self.assertFalse((root/'absent.db').exists())

    def test_cli_passes_both_flags(self):
        with patch('falhv2.capabilities.CapabilityRegistry') as factory, redirect_stdout(io.StringIO()):
            factory.return_value.plan_anchors.return_value = {}
            main(['plan-anchors', '--station-spacing-m', '0', '--dry-run', '--no-export'])
            kw = factory.return_value.plan_anchors.call_args.kwargs
            self.assertTrue(kw['dry_run'])
            self.assertFalse(kw['export_artifacts'])
            self.assertEqual(kw['station_spacing_m'], 0.)

    def test_partial_coverage_still_runs_both_stages(self):
        # Weighted greedy chooses 0,1,2. The optimum is just 1,2.
        stations = [Station(i, 1, (0, i), (float(i), 0.)) for i in range(3)]
        pool = CandidateResult([0, 1, 2], [0.], {
            0: {0: set('abcd')}, 1: {0: set('abe')}, 2: {0: set('cdf')}}, {})
        result = select_anchors(pool, stations, list('abcdefg'))
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['selected_cost'], [2, 2])
        self.assertEqual(result['uncovered_object_ids'], ['g'])
        self.assertEqual(result['coverage_fraction'], 6/7)
        self.assertEqual(result['optimization']['stage2']['status'], 'optimal')
        self.assertEqual(result['optimality'], 'supported_pool_lexicographic_optimal')
        empty = select_anchors(CandidateResult([], [0.], {}, {}), [], ['g'])
        self.assertEqual(empty['selected_cost'], [0, 0])
        self.assertEqual(empty['coverage_fraction'], 0.)

    def test_exhausted_repair_never_advertises_false_coverage(self):
        pool = CandidateResult([0], [0.], {0: {0: {'box', 'nested'}}}, {})
        result = select_anchors(pool, [Station(0, 1, (0, 0), (0., 0.))], ['box','nested'])
        view = result['anchors'][0]['observations'][0]
        view['high_density_object_metrics'] = {'box': {'qualified': True}, 'nested': {'qualified': False}}
        result['optimization']['high_density_verification'] = {
            'final': {'rejected_supports': [{'station_index': 0, 'yaw_index': 0, 'object_id': 'nested'}]}}
        checked = retain_confirmed_supports(result, self.objects[:2])
        self.assertEqual(checked['coverage_fraction'], .5)
        self.assertEqual(view['object_ids'], ['box'])
        self.assertEqual(checked['optimality'], 'not_proven')

    def test_dense_matches_exhaustive_numpy_with_roll_and_partial_occlusion(self):
        objects = self.objects + [box('near', [.28, -.1, .9], .09)]
        stations = stations_from_regions(safe_regions({'grid': self.grid.to_scene_grid()}, self.robot))
        yaws = np.array(yaw_grid())
        xy = np.repeat([s.position for s in stations], len(yaws), axis=0)
        headings = np.tile(yaws, len(stations))
        expected = {}
        ref = BoxObserver(self.camera, objects)
        for i, obj in enumerate(objects):
            rows = ref.evaluate_arrays(i, xy, headings)
            for k in np.flatnonzero(rows['qualified']):
                expected.setdefault(divmod(int(k), len(yaws)), set()).add(obj['id'])
        self.assertTrue(expected)
        for executor in ('threads', 'processes'):
            with patch('falhv2.capabilities.anchor_planning.anchor_candidates.cKDTree', wraps=cKDTree) as tree:
                pool = generate_candidates(stations, objects, self.camera, workers=2, executor=executor)
                self.assertEqual(tree.call_count, 1)
            self.assertEqual({(i,y): v for i,ds in pool.supports.items() for y,v in ds.items()}, expected)
            self.assertEqual(pool.diagnostics['nested']['reason'], 'enclosed_by_aabb')
            self.assertEqual(pool.stats['diagnostic_recomputed_pose_pairs'], 0)

    def test_sparse_keeps_counts_and_locally_refines(self):
        scene = {'grid': self.grid.to_scene_grid(), 'objects': self.objects + [box('far', [20,1,1], .1)]}
        result, _, stations, candidates = plan(scene, self.robot, self.cam, station_spacing_m=.4,
                                              project_config=self.config)
        self.assertGreater(result['statistics']['refined_stations'], 0)
        self.assertEqual(result['statistics']['station_count'], len(stations))
        self.assertEqual(len(set(candidates.station_indices)), len(stations))
        self.assertEqual(set(result['covered_object_ids']), {'box','left'})
        self.assertEqual(result['coverage_fraction'], .5)
        self.assertEqual(result['audit_summary']['status'], 'passed')
        self.assertEqual(result['object_diagnostics']['far']['reason'], 'out_of_range')
        for value in (-.1, float('nan'), True):
            with self.assertRaises(ValueError):
                plan(scene, self.robot, self.cam, project_config=self.config, station_spacing_m=value)

    @unittest.skipUnless(default_ray_backend() == 'native', 'optional C++ extension unavailable')
    def test_native_matches_numpy_hits_blockers_and_metrics(self):
        rng = np.random.default_rng(12)
        objects = self.objects + [box(str(i), rng.uniform([-.3,-.4,.5],[.8,.5,1.2]), rng.uniform(.04,.15))
                                  for i in range(14)]
        origins = rng.uniform(-1.5,1.5,(85,2))
        yaws = rng.uniform(-np.pi,np.pi,85)
        ref = BoxObserver(self.camera, objects)
        fast = BoxObserver(self.camera, objects, ray_backend='native')
        for i in range(len(objects)):
            a, b = (o.evaluate_arrays(i, origins, yaws) for o in (ref, fast))
            for key in a.columns:
                np.testing.assert_equal(a[key], b[key], err_msg=key)
            np.testing.assert_equal(a.blockers, b.blockers)


if __name__ == '__main__':
    unittest.main()
