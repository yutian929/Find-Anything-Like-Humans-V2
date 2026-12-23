"""Revisit a clipped horizontal footprint without chopping off its supports."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.box_review import support_fit
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, _Surface


def table(heading=0., error=27., layout="solid"):
    rng = np.random.default_rng(17)
    top = rng.uniform([-.6, -.225, .775], [.6, .225, .805], size=(1300, 3))
    if layout == "corner":
        top = top[(top[:, 0] < -.18) | (top[:, 1] < -.10)]
    elif layout == "rails":
        top = top[(np.abs(top[:, 0]) > .55) | (np.abs(top[:, 1]) > .19)]
    elif layout == "upright":
        top[::2, 0] = -.6
        top[1::2, 1] = .225
        top[:, 2] = rng.uniform(.15, .84, len(top))
    feet = np.repeat([[.57, .26, .20], [-.57, -.26, .20]], repeats=9, axis=0)
    feet[:, 2] = np.tile(np.linspace(.16, .52, 9), 2)
    xyz = np.vstack([top, feet]) @ axes(np.radians(heading)).T + [3., -2., .25]
    surface = _Surface(xyz, np.zeros_like(xyz), np.ones(len(xyz), bool))
    box = _fit_box(surface, np.radians(heading + error), True)
    box = replace(box, center=np.r_[box.center[:2], .72], size=np.r_[box.size[:2], .70])
    return Track(1, box, surface, 0, 100, None, global_id=1, hits=16, state="present", anchor=box)


class SupportRefitTests(TestCase):
    def test_partial_top_preserves_height_and_sparse_feet_at_any_heading(self):
        for heading in (-83., -13., 34., 87., 147.):
            with self.subTest(heading=heading):
                obj = table(heading)
                old, points = obj.box, obj.xyz.copy()
                fitted = support_fit(obj)
                self.assertIsNotNone(fitted)
                error = abs(np.sin(fitted.yaw - np.radians(heading)))
                self.assertLess(error, np.sin(np.radians(4.)))
                self.assertTrue(fitted.partial)
                self.assertEqual(fitted.center[2], old.center[2])
                self.assertEqual(fitted.size[2], old.size[2])
                self.assertLess(np.prod(fitted.size[:2]), .8 * np.prod(old.size[:2]))
                feet = (points[-18:] - fitted.center) @ axes(fitted.yaw)
                self.assertTrue((np.abs(feet) <= .5 * fitted.size + 1e-6).all())
                np.testing.assert_array_equal(obj.xyz, points)
                self.assertIsNone(support_fit(replace(obj, box=fitted, anchor=fitted)))

    def test_partial_rectangle_cannot_collapse_a_larger_established_top(self):
        obj = table()
        large = replace(obj.box, size=obj.box.size * [1.7, 1.6, 1.])
        self.assertIsNone(support_fit(replace(obj, box=large, anchor=large)))

    def test_near_tie_open_frame_and_orthogonal_faces_do_not_rotate(self):
        self.assertIsNone(support_fit(table(error=2.)))
        for layout in ("corner", "rails", "upright"):
            with self.subTest(layout=layout):
                self.assertIsNone(support_fit(table(layout=layout)))

    def test_reject_motion_or_insufficient_direct_depth(self):
        obj = table()
        inferred = replace(obj.surface, measured=np.arange(len(obj.xyz)) % 2 == 0)
        for change in (dict(hits=4), dict(anchor=None), dict(settling_geometry=True),
                       dict(pending_move=object()), dict(motion_step=object()),
                       dict(articulation=object()), dict(replacement=object()), dict(surface=inferred)):
            self.assertIsNone(support_fit(replace(obj, **change)))
