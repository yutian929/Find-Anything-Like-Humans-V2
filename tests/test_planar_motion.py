"""Exercise identical depth evidence with either pivot and either stationary region."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import FaceMotion, PlanarFace
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import Update, _Surface
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame


def panel_scene(angle, side, moving, index, hide=False):
    h, w = 140, 180
    k = np.array([[145., 0., w/2], [0., 145., h/2], [0., 0., 1.]])
    pose = np.eye(4)
    pose[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    pose[:3, 3] = [0, -3., 1.]
    y, x = np.indices((h, w))
    rays = np.stack([(x - w/2)/145., np.ones_like(x), -(y - h/2)/145.], axis=-1)
    z = np.full((h, w), 4.5, dtype=np.float32)
    for turn, low, high in [(angle, *moving), (0., -.8, moving[0]), (0., moving[1], .8)]:
        if high <= low:
            continue
        tangent = axes(turn)[:, 0]
        normal = axes(turn)[:, 1]
        pivot = np.array([side * .5, 0., 1.])
        denom = rays @ normal
        t = ((pivot-pose[:3, 3]) @ normal) / np.where(abs(denom) > 1e-6, denom, 1e-6)
        hit = pose[:3, 3] + rays * t[..., None]
        along = (hit - pivot) @ tangent * -side
        within = (t > 0) & (along >= 0) & (along <= 1) & (hit[..., 2] >= 1+low) & (hit[..., 2] <= 1+high)
        z[within] = np.minimum(z[within], t[within])
    return Frame(index, index, (index + 1)*500_000_000, k, pose, None, z,
                 np.ones((h,w), dtype=bool) if hide else None, [])


def new_face():
    box = Box(np.array([0., 0., 1.]), np.array([1., .04, 1.6]), 0.)
    ax, az = np.meshgrid(np.linspace(-.5,.5,40), np.linspace(.2,1.8,40))
    xyz = np.column_stack([ax.ravel(), np.zeros(ax.size), az.ravel()]).astype('f')
    track = SimpleNamespace(anchor=box, box=box, surface=_Surface(xyz, np.zeros_like(xyz, dtype=np.uint8),
                            np.ones(len(xyz), dtype=bool)), geometry_revision=0, local_track_id=42,
                            free_cells={}, key="arbitrary", label="unseen class")
    return track, FaceMotion(PlanarFace.from_track(track,.025))


class PlanarMotionTest(unittest.TestCase):
    def test_slow_frames_verify_a_reference_but_stale_evidence_expires(self):
        for gap_s, expected in ((2, True), (8, False)):
            with self.subTest(gap_s=gap_s):
                track, motion = new_face()
                frame = panel_scene(0., 1, (-.8, .8), 1)
                motion.observe(frame, track, Update(), max_gap_s=2.5)
                later = replace(frame, stamp_ns=frame.stamp_ns + int(gap_s * 1e9))
                motion.observe(later, track, Update(), max_gap_s=2.5)
                self.assertEqual(motion.verified, expected)

    def test_rotations_and_fixed_part(self):
        for side, bounds in [(-1, (-.8, .8)), (1, (0., .8)), (-1, (-.8, 0.))]:
            with self.subTest(side=side, bounds=bounds):
                track, motion = new_face()
                xyz = track.surface.xyz.copy()
                for i, degrees in enumerate((0., 0., 25., 25., 50., 50., 50.)):
                    motion.observe(panel_scene(np.deg2rad(degrees)*side, side, bounds, i), track, Update())
                self.assertEqual(motion.side, side)
                self.assertAlmostEqual(abs(np.rad2deg(motion.angle)), 50, delta=8)
                self.assertEqual(motion.whole, bounds == (-.8,.8))
                if not motion.whole:
                    fixed = xyz[:,2] < .75 if bounds[0] == 0 else xyz[:,2] > 1.25
                    np.testing.assert_allclose(track.surface.xyz[fixed],xyz[fixed])
                    self.assertIsNotNone(motion.as_dict()["geometry"])
                previous = motion.checkpoint()
                motion.observe(panel_scene(0.,side,bounds,7,hide=True),track,Update())
                self.assertEqual(previous,motion.checkpoint())
                self.assertEqual(FaceMotion.restore(previous).as_dict(), motion.as_dict())
                for i in (8,9,10):
                    motion.observe(panel_scene(0.,side,bounds,i),track,Update())
                self.assertEqual(motion.angle,0)
                np.testing.assert_allclose(track.surface.xyz,xyz,atol=1e-5)

    def test_one_view_and_occlusion_cannot_start_motion(self):
        track, motion = new_face()
        for i, (angle, hidden) in enumerate([(0,False),(0,False),(.7,False),(.7,True),(0,False)]):
            motion.observe(panel_scene(angle, 1, (-.8,.8), i, hide=hidden),track,Update())
        self.assertEqual(motion.side,0)
        self.assertEqual(motion.as_dict()["state"], "reference")

    def test_part_roundtrip_in_checkpoint_and_published_box(self):
        from falhv2.map_maintainer.object_map.instance_mapping.algorithm import published_corners
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import box_corners
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import _View, Track
        from falhv2.map_maintainer.object_map.instance_mapping.models import Observation
        from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import (
            decode_arrays, encode_arrays, restore_track, track_arrays, track_record)
        sample, motion = new_face()
        old = sample.surface
        obs = Observation(1, "panel", 1., sample.box, old.xyz, old.colors, np.empty(0, int), (0, 0, 0, 0))
        view = _View(obs, old, np.zeros(1,bool), None, np.array([0.,-3.,1.]))
        track = Track(1, sample.box, old, 0, 0, view, global_id=1, state="present", anchor=sample.box,
                      articulation=motion)
        for i, deg in enumerate((0,0,26,26,48,48)):
            motion.observe(panel_scene(np.deg2rad(deg), 1, (0,.8), i), track, Update())
        self.assertFalse(motion.whole)
        self.assertGreater(np.ptp(published_corners(track),axis=0)[1], .3)
        self.assertLess(track.box.size[1], .1)
        restored = restore_track(1, 1, track_record(track), decode_arrays(encode_arrays(track_arrays(track))))
        self.assertEqual(motion.as_dict(), restored.articulation.as_dict())
        np.testing.assert_allclose(published_corners(track), published_corners(restored))
        for i in (6,7,8):
            restored.articulation.observe(panel_scene(0., 1, (0,.8),i), restored, Update())
        np.testing.assert_allclose(published_corners(restored), box_corners(sample.box))
        np.testing.assert_allclose(restored.xyz, old.xyz, atol=1e-5)
