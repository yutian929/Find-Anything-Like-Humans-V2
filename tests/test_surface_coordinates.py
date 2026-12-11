import unittest
from dataclasses import replace
import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.surface_updates import MeasuredSurfaceMap
from falhv2.map_maintainer.object_map.instance_mapping.mapping.view_surface import AdaptiveSurfaceMap
from test_measured_surfaces import frame


class ChangingViewTest(unittest.TestCase):
    def test_past_depth_keeps_its_capture_pose(self):
        world = MeasuredSurfaceMap()
        for i in range(3):
            pose = np.eye(4)
            pose[0, 3] = .04 * i
            item = replace(frame(i, 1.5), T_map_camera=pose)
            world.update(item)
            np.testing.assert_allclose(world._recent_depth[-1][3], pose[:3])

    def test_translation_maps_new_area_and_keeps_old_area(self):
        surface = AdaptiveSurfaceMap()
        for i in range(5):
            pose = np.eye(4)
            if i >= 2:
                pose[0, 3] = 1.
            surface.update(replace(frame(i, 1.5), T_map_camera=pose))
        self.assertIsInstance(surface.layer, MeasuredSurfaceMap)
        self.assertLess(surface.xyz[:, 0].min(), -.65)
        self.assertGreater(surface.xyz[:, 0].max(), 1.65)
