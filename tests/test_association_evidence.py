"""Regressions for measured surface relations and exact geometry kernels."""
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.consolidation import _surface_patch
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import _Surface, _order_depth_pixels, _voxel_rows
from falhv2.map_maintainer.object_map.instance_mapping.models import Box


class AssociationEvidenceTests(unittest.TestCase):
    def test_visibility_order_retains_sub_float32_depth_and_stable_ties(self):
        rng = np.random.default_rng(13)
        pixels = rng.integers(0, 40, 2000)
        depth = rng.uniform(0.1, 5.0, len(pixels))
        # Force exact duplicates and differences invisible to float32 at 2m.
        pixels[:8] = 19
        depth[:8] = 2. + np.array([0., 0., 1e-11, -1e-11, 1e-11, 0., 0., -2e-11])
        np.testing.assert_array_equal(_order_depth_pixels(pixels, depth), np.lexsort((depth, pixels)))

    def test_voxels_preserve_first_measured_point_and_extreme_coordinates(self):
        rng = np.random.default_rng(21)
        xyz = rng.integers(-9, 12, (2000, 3)).astype(float)
        measured = rng.random(len(xyz)) > 0.2
        for wide in (False, True):
            if wide:
                xyz[-4:, 1] = 1 << 23
            x, y, z = xyz.T
            ordered = np.lexsort((~measured, z, y, x))
            changed = np.any(xyz[ordered[1:]] != xyz[ordered[:-1]], axis=1)
            np.testing.assert_array_equal(_voxel_rows(xyz, measured, 1.), ordered[np.r_[True, changed]])

    def test_attached_patch_requires_contact_in_any_orientation(self):
        u, v = np.meshgrid(np.linspace(-.30, .30, 61), np.linspace(-.20, .20, 41))
        plane = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], axis=1)
        patch = plane[(np.abs(plane[:, 0]) < .05) & (np.abs(plane[:, 1]) < .04)]
        def observation(points):
            return (_Surface(points, np.zeros((len(points), 3), dtype=np.uint8), np.ones(len(points), dtype=bool)),
                    Box(points.mean(axis=0), np.maximum(np.ptp(points, axis=0), .01), 0.))
        for axes in ([0, 1, 2], [0, 2, 1], [2, 0, 1]):
            parent, parent_box = observation(plane[:, axes])
            for separation, expected in [(0., True), (.020, False)]:
                child, child_box = observation((patch + np.array([0., 0., separation]))[:, axes])
                self.assertEqual(_surface_patch(parent, parent_box, child, child_box, .95), expected)
