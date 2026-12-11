"""Check geometry under class renaming, alternate world axes and camera calibration."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial import cKDTree

from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_refinement import (
    RefinementSettings, _structural_surface,
)
from falhv2.map_maintainer.object_map.instance_mapping.frontend.mask_overlap import contained_surface
from falhv2.map_maintainer.object_map.instance_mapping.frontend.metric_depth import verified_depth
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, project_depth
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import panel_alignment
from falhv2.map_maintainer.object_map.instance_mapping.models import Box


class GeometricEvidenceTests(unittest.TestCase):
    def test_background_continuation_requires_a_continuous_boundary(self):
        y, x = np.indices((80, 90))
        points = np.stack((x * .030, np.ones(x.shape), y * .032), axis=-1).astype(np.float32)
        mask = (x > 12) & (x < 71) & (y > 11) & (y < 66)
        valid = np.ones_like(mask)
        lab = np.full((*mask.shape, 3), 120, np.uint8)

        def review():
            return _structural_surface(mask, points, valid, lab, mask.mean(), RefinementSettings())

        self.assertEqual(review(), "wall_plane")
        # A thin seam delineates a flush surface of the same material. Median
        # color of the object and its surrounding ring is still identical.
        lab[mask & ((x == 13) | (x == 70) | (y == 12) | (y == 65))] = 40
        self.assertIsNone(review())

    def test_explicit_surface_requires_a_matching_visible_owner(self):
        part = {"label": "bench top", "xyxy": (10, 10, 40, 40)}
        owner = {"label": "wooden bench", "xyxy": (2, 3, 48, 70)}
        boxes = [part, owner]
        names = [b["label"] for b in boxes]
        self.assertTrue(contained_surface(part, names, boxes))
        self.assertFalse(contained_surface({**part, "label": "bench cushion"}, names, boxes))
        self.assertFalse(contained_surface({**part, "xyxy": (20, 10, 80, 40)}, names, boxes))
        self.assertFalse(contained_surface(part, ["work table"], [owner]))

    def test_partial_horizontal_sheet_can_register_along_its_normal(self):
        x, y = np.meshgrid(np.linspace(-0.4, 0.4, 31), np.linspace(-0.3, 0.3, 23))
        xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        offset = np.array([0., 0., .085])
        ref = SimpleNamespace(xyz=xyz, tree=cKDTree(xyz))
        seen = xyz[xyz[:, 0] > -.16] + offset
        view = SimpleNamespace(xyz=seen, measured=np.ones(len(seen), dtype=bool))
        anchor = Box(np.zeros(3), np.array([.80, .60, .01]), 0.)
        clipped = Box(np.median(seen, axis=0), np.array([.56, .60, .015]), 0., True)
        estimate, residual = panel_alignment(ref, anchor, view, clipped)
        np.testing.assert_allclose(estimate, offset)
        np.testing.assert_allclose(residual, 0., atol=1e-9)
        self.assertIsNone(panel_alignment(ref, Box(anchor.center, np.ones(3), 0.), view, clipped))

    def test_single_reflection_does_not_discard_an_otherwise_consistent_completion(self):
        repaired = np.full((120, 160), 1.4, np.float32)
        raw = repaired.copy()
        raw[40:66, 56:84] = 3.2
        raw[:5] = 0
        output, fallback = verified_depth(repaired, raw, (.15, 5.))
        self.assertFalse(fallback)
        self.assertIs(output, repaired)
        self.assertIs(verified_depth(repaired, np.zeros_like(raw), (.15, 5.))[0], repaired)

    def test_inconsistent_model_uses_witnesses_and_limits_hole_filling(self):
        raw = np.full((120, 160), 2.4, np.float32)
        repaired = np.full_like(raw, .8)
        repaired[12:32, 12:32] = 2.4
        raw[19:22, 19:22] = 0
        raw[60:70, 65:80] = np.nan
        raw[85, 92] = .2
        output, fallback = verified_depth(repaired, raw, (.15, 5.))
        self.assertTrue(fallback)
        self.assertAlmostEqual(output[50,50], 2.4, places=5)
        self.assertAlmostEqual(output[20,20], 2.4, places=5)
        self.assertEqual(output[65,70], 0.)
        self.assertEqual(output[85,92], 0.)

    def test_reliable_distant_surface_survives_coherent_model_error(self):
        height, width = 144, 224
        y, x = np.indices((height, width))
        raw = (5.65 + .08 * x / width + .025 * np.sin(y)).astype(np.float32)
        repaired = raw * .33
        # At the right of the image the model already agrees with the sensor,
        # including over a sensor hole. A far-depth edge splits the two surfaces.
        raw[:, 140:] += .60
        repaired[:, 140:] = raw[:, 140:]
        raw[70:72, 182:184] = 0.
        selected, changed = verified_depth(repaired, raw, (.1, 7.))
        self.assertTrue(changed)
        np.testing.assert_array_equal(selected[10:130, 20:125], raw[10:130, 20:125])
        np.testing.assert_allclose(selected[70:72, 182:184], repaired[70:72, 182:184])
        np.testing.assert_allclose(selected[:,139:141], raw[:,139:141])

    def test_only_sparse_or_spatially_local_raw_cannot_invalidate_the_model(self):
        ref = np.full((192, 256), 2., np.float32)
        for sl in (np.s_[72:104, 90:126], np.s_[5:16, 70:202]):
            sensor = np.zeros_like(ref)
            sensor[sl] = 6.
            result, changed = verified_depth(ref, sensor, (.1, 7.))
            self.assertFalse(changed)
            self.assertIs(result, ref)

    def test_camera_change_skew_and_sparse_depth_preserve_pixel_alignment(self):
        y, x = np.indices((19, 23))
        pose = np.array([[0., 0., 1., 1.4], [-1., 0., 0., .7], [0., -1., 0., -.1], [0., 0., 0., 1.]])
        rgb = np.stack([x, y, x+y], axis=-1).astype(np.uint8)
        ids = (x % 4).astype(np.uint16)
        depth = np.where(y % 3 > 0, 1.5+.004*x, 0.).astype(np.float32)
        for fx in (31., 40., 31.):
            K = np.array([[fx,.1,11.],[0.,33.,9.],[0.,0.,1.]])
            cloud = project_depth(depth, rgb, ids, Camera(K, pose, "map"), (.1, 4.))
            v, u = np.divmod(cloud.pixel_indices, depth.shape[1])
            ref = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(K).T
            world = (ref * depth[v, u, None]) @ pose[:3,:3].T + pose[:3,3]
            np.testing.assert_allclose(cloud.xyz, world, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(cloud.rgb, rgb[v,u])
            np.testing.assert_array_equal(cloud.instance_ids, ids[v,u])


if __name__ == "__main__":
    unittest.main()
