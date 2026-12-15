"""Preserve view coverage, sparse arrivals and exact encoder row alignment."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from test_instance_tracking import capture, front_view, observation
from falhv2.map_maintainer.object_map.instance_mapping.algorithm import InstanceMapAlgorithm
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_geometry import (
    _linear_quantiles, _remove_small_components,
)
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_orientation import _cross_rows
from falhv2.map_maintainer.object_map.instance_mapping.mapping.motion_pair import confirmed_landings
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _views, _voxel_rows
from falhv2.map_maintainer.object_map.instance_mapping.mapping.surface_fusion import _balanced_rows
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig


class GeometryEquivalence(unittest.TestCase):
    def test_geometry_quantiles_and_normals_match_numpy(self):
        rng = np.random.default_rng(37)
        for dtype in (np.float32, np.float64):
            for n in (1, 25, 101, 574, 3200):
                points = rng.normal(size=(n, 3)).astype(dtype)
                for values, q in ((points[:, 2], (.2, .5, .8)), (points.T, (.01, .99))):
                    np.testing.assert_array_equal(_linear_quantiles(values, q), np.quantile(values, q, axis=-1))
                np.testing.assert_array_equal(_cross_rows(points, points[::-1]), np.cross(points, points[::-1]))

    def test_only_component_survives_even_below_minimum(self):
        y = np.array([0, 1, 2, 0])
        x = np.array([1, 2, 3, 9])
        self.assertIsNone(_remove_small_components(y[:3], x[:3], 8))
        np.testing.assert_array_equal(_remove_small_components(y, x, 8), [True, True, True, False])


class ComplementaryGeometry(unittest.TestCase):
    def test_actual_replacement_must_cover_the_old_depth_extent(self):
        def frame(index, thickness, partial=False):
            return front_view(index, (-.4, .4), (.1, .75), thickness=thickness, partial=partial)

        tracker = MapTracker(TrackerConfig(complement_views=True))
        for index in range(3):
            tracker.update(frame(index, .30, partial=True))
        track = tracker.tracks[1]
        track.recent_geometry = _views(frame(4, .015), tracker.config)[0]
        current = frame(5, .30)
        change = tracker._fusion.fuse_surface(track, _views(current, tracker.config)[0], current)
        self.assertNotEqual(change, 'complete_view')
        self.assertGreater(track.box.size[1], .27)

    def test_full_budget_keeps_each_coarse_cell_and_measured_priority(self):
        xyz = np.zeros((41, 3))
        xyz[:40, 0] = np.arange(40) * .025 + .004
        xyz[-1, 2] = 2.
        observed = np.arange(len(xyz)) % 2 == 1
        rows = _voxel_rows(xyz, observed, .025)
        kept = _balanced_rows(xyz, observed, rows, .025, 25)
        self.assertEqual(len(np.unique(kept)), 25)
        self.assertTrue(set(np.flatnonzero(observed)) <= set(kept))
        self.assertIn(40, kept)
        np.testing.assert_array_equal(kept, _balanced_rows(xyz, observed, rows, .025, 25))

    def test_confirmation_recovers_another_angle_but_not_distant_geometry(self):
        tracker = MapTracker(TrackerConfig(complement_views=True))
        item = observation(1, 0., width=.20)
        for idx in range(3):
            tracker.update(capture(idx, [item], 2.))
        track = tracker.tracks[1]
        first = track.last_view
        n = len(track.xyz)
        near = _views(capture(3, [observation(2, .015, width=.20, z=1.975)], 1.975), tracker.config)[0]
        far = _views(capture(4, [observation(3, .50, width=.20)], 2.), tracker.config)[0]
        near = replace(near, observer=first.observer + [.08, 0., 0.])
        far = replace(far, observer=near.observer)
        tracker._fusion.complement_seed(track, first, [far])
        self.assertEqual(len(track.xyz), n)
        # Same pose alone cannot add extra samples.
        tracker._fusion.complement_seed(track, first, [replace(near, observer=first.observer)])
        self.assertEqual(len(track.xyz), n)
        tracker._fusion.complement_seed(track, first, [near])
        self.assertGreater(len(track.xyz), n)

    def test_sparse_arrival_requires_two_clear_views_and_unique_source(self):
        cfg = TrackerConfig(verify_new_positions=True, fast_clearance=True, semantic_relocation_m=.85,
                            confirm_deadline_s=.75, removal_evidence_window_s=6.5)
        tracker = MapTracker(cfg)
        item = observation(1, -.6, width=.20, feature=np.array([1., 0.]))
        for idx in range(3):
            tracker.update(capture(idx, [item], 2.))
        track = tracker.tracks[1]
        new = observation(2, .6, width=.2, feature=item.feature)
        frame = capture(15, [new], 3.)
        frame.raw_depth.ravel()[new.pixels] = 2.
        view = _views(frame, cfg)[0]
        history = [capture(idx, [], 3.) for idx in (5, 10)]
        def check(old=(track,), rows=((0, view),), refs=history, current=frame):
            return confirmed_landings(old, rows, refs, current, cfg)
        self.assertIn(0, check())
        self.assertFalse(check(old=[]))
        self.assertFalse(check(rows=[(0, view), (1, view)]))
        self.assertFalse(check(refs=[history[0], capture(10, [], 2.)]))
        self.assertFalse(check(refs=[history[0], capture(10, [], 0.)]))
        self.assertFalse(check(current=replace(frame, person_mask=np.ones_like(frame.raw_depth, bool))))
        self.assertFalse(check(rows=[(0, replace(view, feature=np.array([0., 1.])))]))


class ParallelObservations(unittest.TestCase):
    def test_checked_rows_are_recomputed_after_rejection(self):
        obj = InstanceMapAlgorithm.__new__(InstanceMapAlgorithm)
        detail = SimpleNamespace(enabled=False)
        obj.config = SimpleNamespace(textregion=SimpleNamespace(every=1), textregion_detail=detail)
        calls = []
        def encode(rgb, masks):
            calls.append(len(masks))
            return masks.reshape(len(masks), -1)[:, :1].astype(float) + len(masks)
        obj.encoder = SimpleNamespace(encode=encode)
        a, b = observation(1, -.1), observation(2, .1)
        result = SimpleNamespace(rgb=np.zeros((2, 2, 3), np.uint8), person_mask=None,
                                 cleaned=[SimpleNamespace(instance_id=i, box=x.box, xyz=x.xyz)
                                          for i, x in enumerate([a, b], 1)],
                                 masks=np.array([np.zeros((2, 2)), np.ones((2, 2))], bool))
        frame = capture(1, [], 2.)
        packet = SimpleNamespace(frame_id=1, timestamp_ns=1)
        cap = SimpleNamespace(camera=SimpleNamespace(K=frame.K, target_from_camera=frame.T_map_camera),
                              raw_depth_m=frame.raw_depth)
        with ThreadPoolExecutor(max_workers=1) as obj._geometry_worker:
            obj._collect_geometry = lambda *_: ([b], None, 0.)
            output, _ = obj._observation_frame(packet, cap, result, 1)
            self.assertEqual(calls, [2, 1])
            self.assertEqual(output.observations[0].feature[0], 2.)
            obj._collect_geometry = lambda *_: ([a, b], None, 0.)
            output, _ = obj._observation_frame(packet, cap, result, 2)
            self.assertEqual(calls, [2, 1, 2])
            self.assertEqual([o.feature[0] for o in output.observations], [2., 3.])
