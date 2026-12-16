"""Verify the camera prepass, dense support and per-instance orientation boundaries."""
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from test_instance_tracking import capture, observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_geometry import (
    GeometrySettings, _supported_pixels,
)
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_orientation import instance_axes


class BatchedGeometryTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "Tensor support requires torch")
    def test_support_at_invalid_depth_and_label_boundaries(self):
        import torch
        from falhv2.map_maintainer.object_map.instance_mapping.frontend.tensor_support import tensor_support
        rng = np.random.default_rng(99)
        limits = (.1, 7.)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for radius in (0, 1, 2, 5):
                settings = GeometrySettings(edge_radius_px=radius)
                depth = rng.choice(np.array([0., np.inf, np.nan, .099, .1, .12, 1., 1.03, 7., 7.01],
                                            dtype=np.float32), size=(39, 58))
                ids = np.zeros(depth.shape, np.uint16)
                ids[:, :24] = 1
                ids[:, 24:52] = 65535
                valid = np.isfinite(depth) & (depth >= limits[0]) & (depth <= limits[1])
                expected = _supported_pixels(depth, ids, valid, settings)
                actual = tensor_support(depth, ids, limits, settings, device).cpu().numpy()
                np.testing.assert_array_equal(actual, expected)

    def test_adjacent_contours_have_separate_votes(self):
        rng = np.random.default_rng(2026)
        y, x = np.indices((100, 128))
        ids = np.zeros(x.shape, np.uint16)
        ids[4:84, 5:45] = 1
        ids[4:84, 45:85] = 2
        ids[20:43, 87:112] = 3
        ids[58:95, 95:126] = 3
        ids[34:44, 8:68] = 0
        groups = {key: np.flatnonzero(ids == key) for key in (1, 2, 3)}
        camera = SimpleNamespace(target_from_camera=np.eye(4))
        for sigma in (0., .002, .015, .10):
            depth = (1.6 + .0007*x + rng.normal(0, sigma, x.shape)).astype('f')
            cloud = SimpleNamespace(pixel_indices=np.arange(ids.size), depth_m=depth,
                                    xyz=np.stack((x*.01, depth, y*.01), axis=-1).reshape(-1, 3).astype('f'))
            expected = {}
            for key, rows in groups.items():
                expected.update(instance_axes(cloud, {key: rows}, ids, camera, 4))
            self.assertEqual(expected, instance_axes(cloud, groups, ids, camera, 4))
            self.assertEqual(expected, instance_axes(cloud, dict(reversed(list(groups.items()))), ids, camera, 4))

    def test_same_frame_projection_with_expiration(self):
        direct, overlap = MapTracker(), MapTracker()
        for i in range(9):
            obs = [observation(1, -.4)]
            if i == 3:
                obs.append(observation(2, .4))
            frame = replace(capture(i, obs, 2), stamp_ns=i*500_000_000 + (10_000_000_000 if i >= 4 else 0))
            projected = overlap.project_active(replace(frame, observations=[], person_mask=None))
            original = direct.update(frame)
            batched = overlap.update(frame, projections=projected)
            self.assertEqual(original.assignments, batched.assignments)
            self.assertEqual(original.events, batched.events)
            self.assertEqual(original.associations, batched.associations)
            self.assertEqual(set(direct.tracks), set(overlap.tracks))
            for key in direct.tracks:
                np.testing.assert_array_equal(direct.tracks[key].surface.xyz, overlap.tracks[key].surface.xyz)
