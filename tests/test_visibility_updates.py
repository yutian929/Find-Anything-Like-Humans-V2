from dataclasses import replace
import unittest

import numpy as np

from test_instance_tracking import capture, front_view, observation
from test_planar_motion import new_face, panel_scene
from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import published_cloud
from falhv2.map_maintainer.object_map.instance_mapping.mapping.presence import appearance_clearance
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _project
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, Track, TrackerConfig, _View
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Observation
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import (
    decode_arrays, encode_arrays, restore_track, track_arrays, track_record,
)


def opening(index, angle, item=False, hidden=False):
    frame = panel_scene(np.deg2rad(angle), 1, (0., .8), index, hide=hidden)
    depth = frame.raw_depth.copy()
    depth[depth > 4.] = 3.55
    rgb = np.full((*depth.shape, 3), 120, dtype=np.uint8)
    observations = []
    if item:
        rows, cols = np.mgrid[45:54, 79:88].reshape(2, -1)
        depth[rows, cols] = 3.25
        rgb[rows, cols] = 200
        xyz = np.column_stack(((cols - 90) * 3.25 / 145, np.full(len(rows), .25),
                               1 - (rows - 70) * 3.25 / 145))
        box = Box(xyz.mean(axis=0), np.array([.18, .01, .18]), 0.)
        observations.append(Observation(7, 'item', 1., box, xyz, rgb[rows, cols],
                                        rows * 180 + cols, (79, 45, 88, 54)))
    return replace(frame, raw_depth=depth, rgb=rgb, observations=observations)


class VisibilityTests(unittest.TestCase):
    def test_recent_return_needs_an_independent_approach_view(self):
        for approach in (False, True):
            tracker = MapTracker(TrackerConfig(fast_clearance=True, confirm_deadline_s=.75,
                                               removal_evidence_window_s=6.5))
            item = observation(1, -.4, feature=np.array([1., 0.]))
            for index in range(3):
                tracker.update(capture(index, [item], 2))
            for index in (3, 4):
                tracker.update(capture(index, [], 3))
            self.assertEqual(tracker.tracks[1].state, 'absent')
            previous = observation(2, -.4, z=2.25, feature=item.feature)
            tracker.update(replace(capture(5, [previous] if approach else [], 2.25), stamp_ns=3_000_000_000))
            result = tracker.update(replace(capture(6, [item], 2), stamp_ns=5_000_000_000))
            self.assertEqual(result.assignments[1].startswith('G'), approach)
            self.assertEqual(tracker.tracks[1].state, 'absent')

    def test_rgb_needs_depth_and_comparable_view(self):
        tracker = MapTracker(TrackerConfig(fast_clearance=True))
        for index in range(3):
            tracker.update(front_view(index, (-.35, .35), (.05, .8)))
        track = tracker.tracks[1]
        frame = front_view(3, (-.35, .35), (.05, .8))
        projected = _project(track.surface, frame)
        delta = np.full(len(projected.rows), .08)
        delta[::2] = .25
        changed = frame
        frame = replace(frame, rgb=np.full_like(frame.rgb, 130))

        def evidence(current, difference):
            return appearance_clearance(track, projected, current, projected.measured,
                                        difference > .15, difference, tracker.config)

        self.assertIsNotNone(evidence(changed, delta))
        self.assertIsNone(evidence(frame, delta))
        self.assertIsNone(evidence(changed, np.zeros_like(delta)))
        pose = frame.T_map_camera.copy()
        pose[0, 3] += .3
        self.assertIsNone(evidence(replace(changed, T_map_camera=pose), delta))
        turned = frame.T_map_camera.copy()
        turned[:3, 2] *= -1
        turned[:3, 0] *= -1
        self.assertIsNone(evidence(replace(changed, T_map_camera=turned), delta))

    def test_motion_wins_over_fast_removal(self):
        tracker = MapTracker(TrackerConfig(fast_clearance=True))
        for index in range(3):
            tracker.update(capture(index, [observation(1, -.4)], 2))
        moved = observation(2, .13)
        for index in (3, 4):
            frame = capture(index, [moved], 3)
            frame.raw_depth.flat[moved.pixels] = 2
            result = tracker.update(frame)
        self.assertEqual(result.assignments, {2: 'G1'})
        self.assertNotIn('removed', [event['type'] for event in result.events])

    def test_open_store_close_reopen(self):
        sample, motion = new_face()
        surface = sample.surface
        obs = Observation(1, 'body', 1., sample.box, surface.xyz, surface.colors, np.empty(0, int), (0, 0, 0, 0))
        view = _View(obs, surface, np.zeros(1, bool), None, np.array([0., -3., 1.]))
        parent = Track(1, sample.box, surface, 0, 0, view, global_id=1, state='present',
                       anchor=sample.box, articulation=motion)
        tracker = MapTracker(TrackerConfig(track_planar_motion=True, fast_clearance=True))
        tracker.tracks[1] = parent
        tracker._next_track_id = tracker._next_global_id = 2
        for index, angle in enumerate((0, 0, 60, 60, 60, 60, 60)):
            tracker.update(opening(index, angle, item=index >= 2))
        child = tracker.tracks[2]
        self.assertEqual(child.global_id, 2)
        self.assertIsNotNone(motion.interior)
        self.assertTrue(np.all(motion.interior[1] == 120))
        self.assertGreater(len(published_cloud(parent)[0]), len(surface.xyz))
        restored = restore_track(1, 1, track_record(parent), decode_arrays(encode_arrays(track_arrays(parent))))
        np.testing.assert_array_equal(published_cloud(restored)[0], published_cloud(parent)[0])
        tracker.tracks[1] = restored
        tracker.update(opening(7, 0, hidden=True))
        self.assertNotEqual(restored.articulation.angle, 0)
        for index in range(8, 13):
            tracker.update(opening(index, 0))
        self.assertEqual(restored.articulation.angle, 0)
        self.assertIsNone(restored.articulation.interior)
        np.testing.assert_allclose(published_cloud(restored)[0], surface.xyz, atol=1e-5)
        self.assertEqual(child.state, 'occluded')
        for index in range(13, 17):
            tracker.update(opening(index, 60, item=True))
        self.assertEqual(child.state, 'present')
        for index in range(17, 21):
            tracker.update(opening(index, 60))
        self.assertEqual(child.state, 'absent')

    def test_strong_votes_require_visibility(self):
        tracker = MapTracker(TrackerConfig(fast_clearance=True))
        for index in range(3):
            tracker.update(capture(index, [observation(1, 0)], 2))
        track = tracker.tracks[1]
        for index in range(3, 7):
            frame = capture(index, [], 3)
            tracker.update(replace(frame, person_mask=np.ones_like(frame.raw_depth, bool)))
        self.assertEqual(track.negative_hits, 0)
        tracker.update(capture(7, [], 3))
        self.assertNotEqual(track.state, 'absent')
        tracker.update(capture(8, [], 3))
        self.assertEqual(track.state, 'absent')
