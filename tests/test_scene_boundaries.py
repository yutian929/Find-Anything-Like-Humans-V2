"""Depth edges must not connect neighboring surfaces or span a blind door panel."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.frontend.fusion import fuse_observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.scene_geometry import check_scene
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation


class GrazingPanelTest(TestCase):
    def setUp(self):
        pose = np.eye(4)
        pose[:3, :3] = [[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]]
        pose[2, 3] = 1.5
        self.frame = Frame(0, 0, 0, np.array([[60., 0., 16.], [0., 60., 16.], [0., 0., 1.]]),
                           pose, None, np.zeros((32, 32)), None, [])
        self.box = Box(np.array([.6, -6., 1.2]), np.array([2.4, .12, 2.]), np.pi / 2)

    def panel(self, hollow):
        y, z = np.mgrid[-1.2:1.2:32j, -1.:1.:32j].reshape(2, -1)
        valid = (np.abs(y) > .62) | (np.abs(z) > .78) if hollow else np.ones(y.shape, bool)
        xyz = np.c_[np.zeros_like(y), y, z][valid] + self.box.center
        return Observation(1, "cabinet", .8, self.box, xyz, np.zeros_like(xyz, dtype=np.uint8),
                           np.flatnonzero(valid), (0, 0, 32, 32))

    def test_grazing_returns_bridged_only_by_lintel(self):
        panel = self.panel(True)
        self.assertIsNone(check_scene(panel, self.frame, None, 0.))
        swapped = replace(self.box, size=self.box.size[[1, 0, 2]], yaw=0.)
        self.assertIsNone(check_scene(replace(panel, box=swapped), self.frame, None, 0.))

    def test_grazing_ramp_needs_nonuniform_disagreement(self):
        panel = self.panel(False)
        # A thin, unevenly supported surface without a single clean depth gap.
        pick = (panel.pixels // 32) % 4 != 0
        pick &= (panel.pixels // 32 < 23)
        panel = replace(panel, pixels=panel.pixels[pick], xyz=panel.xyz[pick], colors=panel.colors[pick])
        raw = np.full((32, 32), 4., dtype=np.float32)
        frame = replace(self.frame, raw_depth=raw, depth_hint=raw + .3)
        self.assertIs(check_scene(panel, frame, None, 0.), panel)
        frame.depth_hint[:, :16] = 3.6
        self.assertIsNone(check_scene(panel, frame, None, 0.))
        dense = self.panel(False)
        self.assertIs(check_scene(dense, frame, None, 0.), dense)

    def test_foreground_and_people_explain_an_occluded_center(self):
        panel = self.panel(True)
        for frame in (replace(self.frame, raw_depth=np.full((32, 32), 3.)),
                      replace(self.frame, person_mask=np.ones((32, 32), bool))):
            self.assertIs(check_scene(panel, frame, None, 0.), panel)

    def test_dense_oblique_plane_and_broadside_open_frame_survive(self):
        dense = self.panel(False)
        self.assertIs(check_scene(dense, self.frame, None, 0.), dense)
        frame = self.panel(True)
        self.frame.T_map_camera[:2, 3] = [-3., -6.]
        self.assertIs(check_scene(frame, self.frame, None, 0.), frame)


class DepthSeamTest(TestCase):
    def setUp(self):
        self.raw = np.full((60, 80), 2., np.float32)
        self.raw[:, 50:] = 2.45
        self.guide = self.raw.copy()
        self.mask = np.zeros_like(self.raw, bool)
        self.mask[5:55, 10:50] = True

    def fuse(self):
        y, x = np.nonzero(self.mask)
        pixels = y * self.raw.shape[1] + x
        xyz = np.c_[x * .01, self.raw[y, x], y * .03]
        box = Box(np.array([.3, 2., .9]), np.array([.4, .35, 1.5]), 0.)
        rgb = np.zeros((60, 80, 3), np.uint8)
        obs = Observation(1, "solid", .8, box, xyz, rgb[y, x], pixels, (10, 5, 50, 55))
        out = fuse_observation(obs, self.raw, self.guide, self.mask, None, rgb,
                               np.eye(3), np.eye(4), (.1, 7.))
        return obs, out

    def test_remove_only_depth_between_surfaces(self):
        self.raw[:, 48:50] = 2.25
        obs, out = self.fuse()
        keep = obs.pixels % 80 < 48
        self.assertAlmostEqual(out.box.size[0], np.ptp(out.xyz[:, 0]))
        for field in ("pixels", "xyz", "colors"):
            np.testing.assert_array_equal(getattr(out, field), getattr(obs, field)[keep])

    def test_clean_step_invalid_neighbor_and_continuous_slope(self):
        obs, out = self.fuse()
        self.assertIs(obs, out)
        self.raw[:, 48:50] = 2.25
        self.raw[:, 50:] = 0.
        obs, out = self.fuse()
        self.assertIs(obs, out)
        self.raw[:] = 2. + np.arange(80) * .006
        obs, out = self.fuse()
        self.assertIs(obs, out)

    def test_steep_surface_continues_up_to_background(self):
        self.raw[:, :50] = 1. + np.arange(50) * .02
        self.guide[:] = self.raw
        obs, out = self.fuse()
        self.assertIs(obs, out)
