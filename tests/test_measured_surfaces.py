import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.surface_updates import MeasuredSurfaceMap
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig
from falhv2.map_maintainer.object_map.instance_mapping.mapping.view_surface import ViewSurfaceMap
from falhv2.map_maintainer.object_map.instance_mapping.models import Frame


def frame(index, depth_m, *, person=False):
    K = np.asarray([[84., 0., 45.], [0., 84., 36.], [0., 0., 1.]])
    depth = np.full((72, 90), depth_m, dtype=np.float32)
    mask = np.ones(depth.shape, dtype=bool) if person else None
    return Frame(index, index, int((1 + .5 * index) * 1e9), K, np.eye(4),
                 None, depth, mask, [])


class MeasuredSurfaceTest(unittest.TestCase):
    def test_unknown_and_occlusion_supply_no_clearance(self):
        for factory in (MeasuredSurfaceMap, ViewSurfaceMap):
            with self.subTest(algorithm=factory.__name__):
                surface = factory()
                surface.update(frame(0, 2.25))
                self.assertEqual(len(surface.xyz), 0)
                surface.update(frame(1, 2.25))
                self.assertGreater(len(surface.xyz), 100)
                for i, depth, person in [(2, 0., False), (3, 4.3, True), (4, 1.7, False), (5, 1.7, False)]:
                    self.assertEqual(len(surface.update(frame(i, depth, person=person)).removed.xyz), 0)
                stored = surface.occluded_xyz if isinstance(surface, ViewSurfaceMap) else surface.xyz
                self.assertGreater((abs(stored[:, 2] - 2.25) < .02).sum(), 100)

    def test_clearance_can_precede_a_consistent_replacement(self):
        surface = ViewSurfaceMap()
        for i, z in enumerate((2.25, 2.25, 3.41)):
            surface.update(frame(i, z))
        self.assertGreater(len(surface.xyz), 100)
        evidence = surface.update(frame(3, 3.76))
        self.assertGreater(len(evidence.removed.xyz), 100)
        self.assertEqual(len(evidence.added.xyz), 0)
        self.assertEqual(len(surface.xyz), 0)
        surface.update(frame(4, 3.76))
        self.assertGreater(len(surface.xyz), 100)
        np.testing.assert_allclose(surface.xyz[:, 2], 3.76, atol=.01)

    def test_surface_layer_passes_through_normal_map_update(self):
        for mode in ("off", "world", "view"):
            with self.subTest(mode=mode):
                tracker = MapTracker(TrackerConfig(measured_surface_mode=mode))
                for i in range(2):
                    result = tracker.update(frame(i, 2.1))
                    self.assertEqual(result.events, [])
                if mode == "off":
                    self.assertIsNone(tracker.measured_surface)
                else:
                    self.assertGreater(len(tracker.measured_surface.xyz), 100)
                    self.assertGreater(len(tracker.measured_surface_delta.added.xyz), 100)


if __name__ == '__main__':
    unittest.main()
