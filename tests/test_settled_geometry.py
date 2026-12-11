"""A moving object can settle behind part of its previous silhouette."""
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.surface_fusion import SurfaceFusion
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, TrackerConfig, _Surface, _View
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation


class SettledGeometryTests(unittest.TestCase):
    def test_three_views_confirm_partially_overlapping_landing(self):
        x, y = np.meshgrid(np.linspace(-.24, .24, 20), np.linspace(-.15, .15, 10))
        points = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
        intrinsics = np.array([[240., 0., 120.], [0., 240., 80.], [0., 0., 1.]])
        depth = np.full((160, 240), .8, np.float32)

        def view(x_offset):
            xyz = points + [x_offset, 0., 0.]
            xy = np.rint(xyz @ intrinsics[:2].T).astype(int)
            pixels = xy[:, 1] * depth.shape[1] + xy[:, 0]
            colors = np.full(xyz.shape, 90, np.uint8)
            surface = _Surface(xyz, colors, np.ones(len(xyz), bool))
            box = Box(xyz.mean(axis=0), np.maximum(np.ptp(xyz, axis=0), .01), 0.)
            obs = Observation(1, "item", 1., box, xyz, colors, pixels, (0, 0, 240, 160))
            return _View(obs, surface, np.ones(1, bool), None, np.zeros(3))

        old = view(0.)
        current = view(.15)
        depth.flat[current.observation.pixels] = 1.
        # Most rays hit the new pose or a foreground occluder. Only part of
        # the trailing edge sees the background behind the original surface.
        for pixel in old.observation.pixels.reshape(10, 20)[:9, :3].ravel():
            v, u = divmod(pixel, depth.shape[1])
            depth[v - 1:v + 2, u - 1:u + 2] = 1.4
        frame = Frame(1, 1, 1_000_000_000, intrinsics, np.eye(4), None, depth, None, [])
        box = old.observation.box
        track = Track(1, box, old.surface, 0, 0, old, global_id=1, anchor=box,
                      last_motion_ns=0, combined_span=box.diagonal)
        fusion = SurfaceFusion(TrackerConfig())
        self.assertFalse(fusion._settled_pose_supported(track, current, current, frame))
        track.settling_geometry = True
        for stamp in (1_000_000_000, 1_500_000_000):
            self.assertFalse(fusion._settle_surface(track, current, replace(frame, stamp_ns=stamp)))
        final = replace(frame, stamp_ns=2_000_000_000)
        self.assertEqual(fusion._settle_surface(track, current, final), "landing_pose_corrected")
        np.testing.assert_allclose(track.box.center, current.observation.box.center, atol=.01)
