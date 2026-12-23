"""Floor markings require local depth support, independent of detector labels."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from falhv2.config import load_config as load_system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
from falhv2.map_maintainer.object_map.instance_mapping.mapping.scene_geometry import check_scene
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation


class FloorPatternTests(TestCase):
    def setUp(self):
        transform = np.diag([1., -1., -1., 1.])
        transform[2, 3] = 1.50
        K = np.array([[150., 0., 32.], [0., 150., 32.], [0., 0., 1.]])
        # The actual floor is 5 cm above the nominal map plane.
        self.frame = Frame(0, 0, 0, K, transform, np.full((64, 64, 3), 160, np.uint8),
                           np.full((64, 64), 1.45), None, [])

    def patch(self, *, height=0., thickness=.01, color=140, length=.15):
        x, y = np.meshgrid(np.arange(24, 40), np.arange(24, 40))
        z = .05 + height + np.linspace(-.5, .5, x.size)*thickness
        xyz = np.c_[(x.ravel()-32)*length/15., (32-y.ravel())*.01, z]
        cells = np.zeros((8, 8), bool)
        cells[3:5, 3:5] = True
        box = Box(xyz.mean(0), np.ptp(xyz, axis=0), 0.)
        return Observation(1, 'unknown', .9, box, xyz, np.full_like(xyz, color, dtype=np.uint8),
                           (64*y+x).ravel(), (24, 24, 40, 40), mask_cells=cells.ravel())

    def test_switch_and_legacy_config(self):
        values = dict(load_system_config().l3['object_map'])
        self.assertFalse(load_config(values).build_floor_patterns)
        values.pop('build_floor_patterns')
        self.assertTrue(load_config(values).build_floor_patterns)
        self.assertTrue(load_config(dict(values, build_floor_patterns=True)).build_floor_patterns)
        with self.assertRaisesRegex(ValueError, 'build_floor_patterns'):
            load_config(dict(values, build_floor_patterns='false'))

    def test_local_floor_and_threshold_noise(self):
        for obs in (self.patch(), self.patch(color=10), self.patch(length=.9, thickness=.14),
                    replace(self.patch(), mask_cells=None)):
            self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
            self.assertIsNone(check_scene(obs, self.frame, None, 0., build_floor_patterns=False))

    def test_preserve_raised_or_compact_contrasting_objects(self):
        for obs in (self.patch(height=.03), self.patch(height=.08, length=.9),
                    self.patch(height=.01, thickness=.03, color=25)):
            self.assertIs(check_scene(obs, self.frame, None, 0., build_floor_patterns=False), obs)

    def test_distant_ground_requires_local_depth_agreement(self):
        transform = self.frame.T_map_camera.copy()
        transform[2, 3] = 4.05
        depth = np.full((64, 64), 4.)
        frame = replace(self.frame, T_map_camera=transform, raw_depth=depth, depth_hint=depth.copy())
        noisy = self.patch(height=.065, thickness=.15, length=.75)
        stable = self.patch(height=.065, thickness=.01, length=.75)
        self.assertIsNone(check_scene(noisy, frame, None, 0., build_floor_patterns=False))
        self.assertIs(check_scene(stable, frame, None, 0., build_floor_patterns=False), stable)
        frame.depth_hint.ravel()[noisy.pixels] -= .10
        self.assertIs(check_scene(noisy, frame, None, 0., build_floor_patterns=False), noisy)

    def test_contrasting_strands_with_ground_between_them(self):
        sample = self.patch(height=.006, thickness=.02, color=160, length=.21)
        sample.colors[::4] = 40
        self.assertIs(check_scene(sample, self.frame, None, 0., build_floor_patterns=False), sample)

    def test_ignore_underground_tail_before_deciding_ground_relief(self):
        sample = self.patch()
        sample.xyz[::6, 2] = -.50
        box = replace(sample.box, center=np.array([0., 0., -.22]), size=np.array([.15, .15, .56]))
        obs = replace(sample, box=box)
        self.assertIsNotNone(check_scene(obs, self.frame, None, 0.))
        self.assertIsNone(check_scene(obs, self.frame, None, 0., build_floor_patterns=False))

    def test_large_floor_filling_view_needs_raw_and_guide(self):
        broad = self.patch(length=1.9)
        broad.xyz[:, 1] *= 7
        obs = replace(broad, box=replace(broad.box, size=np.ptp(broad.xyz, axis=0)),
                      mask_cells=np.ones(64, bool), mask_bbox=(0, 0, 64, 64))
        frame = replace(self.frame, depth_hint=self.frame.raw_depth.copy())
        self.assertIsNone(check_scene(obs, frame, None, 0., build_floor_patterns=False))
        frame.depth_hint[:] = 1.15
        self.assertIs(check_scene(obs, frame, None, 0., build_floor_patterns=False), obs)

    def test_no_rejection_without_independent_measurements(self):
        obs = self.patch()
        for frame in (replace(self.frame, person_mask=np.ones((64, 64), bool)),
                      replace(self.frame, raw_depth=np.zeros((64, 64))),
                      replace(self.frame, raw_depth=np.full((64, 64), 1.))):
            self.assertIs(check_scene(obs, frame, None, 0., build_floor_patterns=False), obs)
        masked = replace(obs, mask_cells=np.ones(64, bool))
        self.assertIs(check_scene(masked, self.frame, None, 0., build_floor_patterns=False), masked)
