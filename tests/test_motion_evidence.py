"""Adversarial cases for measured motion, occlusion and RGB outline bounds."""
from dataclasses import replace
from unittest import TestCase
import numpy as np

from test_instance_tracking import capture, observation
from test_planar_motion import new_face, panel_scene
from falhv2.map_maintainer.object_map.instance_mapping.mapping.motion_pair import paired_moves
from falhv2.map_maintainer.object_map.instance_mapping.mapping.outline import extend_outline, outline_height
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig, Update, _views
from falhv2.map_maintainer.object_map.instance_mapping.models import Box


def reading(frame_id, item):
    frame = capture(frame_id, [item], 4.)
    frame.raw_depth.flat[item.pixels] = 2.
    return frame


class PairedMotionTest(TestCase):
    def setUp(self):
        self.old = observation(1, -.30, width=.22, feature=np.array([1., 0.]))
        self.new = observation(2, .30, width=.22, feature=np.array([1., 0.]))
        self.config = TrackerConfig(semantic_relocation_m=.85)
        self.tracker = MapTracker(self.config)
        for i in range(3):
            self.tracker.update(reading(i, self.old))
        self.track = next(iter(self.tracker.tracks.values()))
        self.now = reading(3, self.new)

    def moves(self, frame):
        return paired_moves([self.track], _views(frame, self.config), {}, set(), set(),
                            self.tracker._depth_history, frame, self.config)

    def test_reuse_confirmed_id_after_two_sided_change(self):
        self.assertEqual(len(self.moves(self.now)), 1)
        update = self.tracker.update(self.now)
        self.assertEqual(update.assignments[2], self.track.key)
        self.assertTrue(any(e['type'] == 'paired_motion' for e in update.events))
        self.assertAlmostEqual(self.track.box.center[0], .3, places=2)

    def test_already_occupied_destination(self):
        for ref in self.tracker._depth_history:
            ref.raw_depth.flat[self.new.pixels] = 2.
        self.assertFalse(self.moves(self.now))

    def test_unknown_source_is_not_free_space(self):
        for depth in (0., np.nan, 1.4, 2.):
            self.now.raw_depth.flat[self.old.pixels] = depth
            self.assertFalse(self.moves(self.now))
        mask = np.zeros_like(self.now.raw_depth, dtype=bool)
        mask.flat[self.old.pixels] = True
        self.now.raw_depth.flat[self.old.pixels] = 4.
        self.assertFalse(self.moves(replace(self.now, person_mask=mask)))

    def test_ambiguous_or_incompatible_appearance(self):
        other = replace(self.new, local_id=3)
        self.assertFalse(self.moves(replace(self.now, observations=[self.new, other])))
        for feature in (None, np.array([0., 1.]), np.ones(4)):
            self.assertFalse(self.moves(replace(self.now, observations=[replace(self.new, feature=feature)])))

    def test_no_jump_after_camera_turn(self):
        pose = self.now.T_map_camera.copy()
        pose[0, 3] += .19
        self.assertFalse(self.moves(replace(self.now, T_map_camera=pose)))

    def test_expired_depth_cannot_establish_motion(self):
        self.assertFalse(self.moves(replace(self.now, stamp_ns=20_000_000_000)))
        with self.assertRaises(ValueError):
            TrackerConfig(semantic_relocation_m=-1.)


class PoseTest(TestCase):
    def test_single_exposure_after_verified_reference(self):
        for side in (-1, 1):
            tr, m = new_face()
            for i, angle in enumerate([0., 0., .54]):
                fr = panel_scene(side * angle, side, (-.8,.8), i)
                m.observe(fr, tr, Update(), verify_pose_changes=True)
            self.assertEqual(m.side, side)
            self.assertTrue(m.whole)
            self.assertGreater(abs(m.angle), .35)
            angle = m.angle
            m.observe(panel_scene(0., side, (-.8,.8), 3, hide=True), tr, Update(), verify_pose_changes=True)
            self.assertEqual(m.angle, angle)
            m.observe(panel_scene(0., side, (-.8,.8), 4), tr, Update(), verify_pose_changes=True)
            self.assertEqual(m.angle, 0.)

    def test_stationary_region_stays_fixed(self):
        tr, m = new_face()
        orig = tr.surface.xyz.copy()
        for i, angle in enumerate([0., 0., .55, .55, .55]):
            m.observe(panel_scene(angle, 1, (0., .8), i), tr, Update(), verify_pose_changes=True)
        self.assertEqual(m.side, 1)
        self.assertFalse(m.whole)
        fixed = orig[:,2] < .75
        np.testing.assert_allclose(tr.surface.xyz[fixed], orig[fixed])

    def test_blind_strip_extends_only_the_box(self):
        f = panel_scene(0., 1, (-.8, .8), 0)
        f.raw_depth[29:51] = 0
        grid = np.ones(((140+7)//8, (180+7)//8), dtype=bool)
        b = Box(np.array([0.,0.,.8]), np.array([1., .07, 1.2]), 0.)
        pixels = np.arange(51*180+70, 51*180+290)
        obs = replace(observation(1, .0), box=b, mask_bbox=(65,30,115,109),
                      mask_cells=grid.ravel(), pixels=pixels)
        original = f.raw_depth.copy()
        height = outline_height(obs, f)
        self.assertAlmostEqual(height, 1.83, places=2)
        self.assertIs(extend_outline(b, None, height), b)
        self.assertIs(extend_outline(b, height-.2, height), b)
        result = extend_outline(b, height, height)
        self.assertAlmostEqual(result.center[2] - .5 * result.size[2], .2)
        np.testing.assert_array_equal(f.raw_depth, original)
        self.assertIsNone(outline_height(obs, replace(f, person_mask=np.ones_like(original, dtype=bool))))
        f.raw_depth[29:51] = 1.
        self.assertIsNone(outline_height(obs, f))
