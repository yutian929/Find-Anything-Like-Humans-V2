"""A departing rigid face must be seen through over a two-dimensional region."""

import numpy as np
import unittest

from falhv2.map_maintainer.object_map.instance_mapping.mapping.relocation import _broad_face_cleared


def check_face(tilt):
    x, y = np.meshgrid(np.linspace(-.3, .3, 18), np.linspace(-.3, .3, 18))
    # Two opposing sides. Only one is seen through, the other is hidden.
    face = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    points = np.vstack((face, face + [0, 0, .31]))
    sine, cosine = np.sin(tilt), np.cos(tilt)
    rotation = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    points = points @ rotation.T
    clear = np.arange(len(points)) < len(face)
    found = _broad_face_cleared(points, clear, np.ones(len(points), bool), .040)
    np.testing.assert_array_equal(found, clear)


class RelocationClearanceTests(unittest.TestCase):
    def test_orientations(self):
        for tilt in (0.0, .71, np.pi / 2):
            with self.subTest(tilt=tilt):
                check_face(tilt)

    def test_half_plane_or_single_line_does_not_confirm_whole_face(self):
        x, y = np.meshgrid(np.linspace(-.3, .3, 40), np.linspace(-.3, .3, 40))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        all_rays = np.ones(len(points), bool)
        for through in (points[:, 1] > 0, np.abs(points[:, 1]) < .01):
            self.assertIsNone(_broad_face_cleared(points, through, all_rays, .040))
