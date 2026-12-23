"""RGB-D revisit alignment must correct a view without changing its source pose."""
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.revisit_alignment import (
    RevisitAlignment, _estimate,
)
from test_scene_duplicates import panel


def transform(angle=.06, shift=(.04, -.07)):
    c, s = np.cos(angle), np.sin(angle)
    delta = np.eye(4)
    delta[:2, :2] = [[c, -s], [s, c]]
    delta[:2, 3] = shift
    return delta


def moved(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.points = rng.uniform((-1., 1., .1), (1., 3., 1.8), size=(100, 3))
        frame = panel(0)
        # Distributed texture over two different ranges.
        rgb = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
        frame.raw_depth[:, 100:] += .8
        self.frame = replace(frame, rgb=rgb)
        self.alignment = RevisitAlignment()

    def test_outliers_do_not_change_rigid_fit(self):
        target = moved(self.points, transform())
        target[::4] += 2.
        result = _estimate(self.points, target, np.zeros(3))
        np.testing.assert_allclose(result, transform(), atol=1.e-6)

    def test_small_or_excessive_motion_and_inconsistent_depth_are_rejected(self):
        for delta in (transform(0., (.01, 0.)), transform(.16), transform(0., (.21, 0.))):
            self.assertIsNone(_estimate(self.points, moved(self.points, delta), np.zeros(3)))
        target = moved(self.points, transform())
        target[:55, 2] += .24
        self.assertIsNone(_estimate(self.points, target, np.zeros(3)))
        target[:55] = np.nan
        self.assertIsNone(_estimate(self.points, target, np.zeros(3)))

    def test_moving_panel_and_local_patch_cannot_drag_the_scene(self):
        plane = self.points.copy()
        plane[:, 0] = 2.
        for src in (plane, self.points / 10., self.points[:10]):
            self.assertIsNone(_estimate(src, moved(src, transform()), np.zeros(3)))

    def test_person_or_invalid_depth_cannot_seed_keyframes(self):
        frame = self.frame
        for candidate in (replace(frame, person_mask=np.ones_like(frame.raw_depth, bool)),
                          replace(frame, raw_depth=np.zeros_like(frame.raw_depth)),
                          replace(frame, rgb=None)):
            self.assertIs(self.alignment.align(candidate), candidate)
            self.assertFalse(self.alignment.views)

    def test_image_matches_correct_camera_observation_and_context_together(self):
        ref = self.frame
        self.assertIs(self.alignment.align(ref), ref)
        obs = ref.observations[0]
        delta = transform(.055, (.05, .04))
        drifted = replace(obs, xyz=moved(obs.xyz, delta),
                          box=replace(obs.box, yaw=.055, center=moved(obs.box.center, delta)))
        view = replace(ref, T_map_camera=delta @ ref.T_map_camera, observations=[drifted])
        # Recent frames and repeated nearly identical frames should not be adjusted.
        self.assertIs(self.alignment.align(view), view)
        self.assertIsNone(self.alignment.correction(replace(ref, stamp_ns=12_000_000_000)))
        for stamp in (12_000_000_000, 25_000_000_000):
            current = replace(view, stamp_ns=stamp)
            aligned = self.alignment.align(current)
            self.assertEqual(len(self.alignment.views), 1)
            self.assertEqual(aligned.stamp_ns, current.stamp_ns)
            self.assertIs(aligned.raw_depth, current.raw_depth)
            np.testing.assert_allclose(current.T_map_camera, delta @ ref.T_map_camera)
            np.testing.assert_allclose(aligned.T_map_camera, ref.T_map_camera, atol=1.e-6)
            np.testing.assert_allclose(aligned.context_transform @ delta, np.eye(4), atol=1.e-6)
            item, = aligned.observations
            np.testing.assert_allclose(item.xyz, obs.xyz, atol=1.e-6)
            np.testing.assert_allclose(item.box.center, obs.box.center, atol=1.e-6)
            self.assertAlmostEqual(item.box.yaw, obs.box.yaw)
            self.assertIs(item.pixels, obs.pixels)

    def test_continuous_pan_cannot_trigger_a_false_revisit(self):
        from unittest.mock import patch
        from falhv2.map_maintainer.object_map.instance_mapping.mapping import revisit_alignment

        def view(i, angle, shift=(0., 0.)):
            return replace(self.frame, stamp_ns=(i+1)*1_000_000_000,
                           T_map_camera=transform(angle, shift) @ self.frame.T_map_camera)
        for away in (view(13, 1.8), view(13, 0., (1.2, .3))):
            align = RevisitAlignment()
            with patch.object(revisit_alignment, "_match", return_value=transform()) as match:
                for i in range(13):
                    self.assertIsNone(align.correction(view(i, i*.06)))
                match.assert_not_called()
                self.assertIsNone(align.correction(away))
                self.assertIsNotNone(align.correction(view(14, 0.)))
                match.assert_called_once()

    def test_partial_overlap_can_bridge_one_turn_but_cannot_chain(self):
        from unittest.mock import patch
        from falhv2.map_maintainer.object_map.instance_mapping.mapping import revisit_alignment

        align = self.alignment
        align.align(self.frame)
        raw, = align.views
        later = replace(self.frame, stamp_ns=10_000_000_000)
        delta = transform()
        with patch.object(revisit_alignment, "_match", return_value=delta):
            align.align(later)
        bridge, = align.overlaps
        np.testing.assert_allclose(bridge.xyz, moved(raw.xyz, delta))
        # The extra lookup is eligible only after the same minimum time gap.
        with patch.object(revisit_alignment, "_match", return_value=None) as match:
            self.assertIsNone(align.correction(replace(later, stamp_ns=12_000_000_000)))
            self.assertEqual(match.call_count, 1)
        pose = self.frame.T_map_camera.copy()
        pose[0, 3] += .18
        with patch.object(revisit_alignment, "_match", side_effect=[None, delta]) as match:
            result = align.align(replace(later, stamp_ns=20_000_000_000, T_map_camera=pose))
            self.assertIs(match.call_args.args[1], bridge)
            self.assertIs(result.context_transform, delta)
        self.assertEqual(len(align.views), 1)
        self.assertEqual(len(align.overlaps), 1)
