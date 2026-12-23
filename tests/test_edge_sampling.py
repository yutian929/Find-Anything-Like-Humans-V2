"""A neighbouring measured view can corroborate gaps, never explain a new end by itself."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.extent_review import _edge_limit
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import _Surface


def surface(xyz):
    return _Surface(xyz, np.zeros(xyz.shape, np.uint8), np.ones(len(xyz), bool))


class EdgeSamplingTests(unittest.TestCase):
    def setUp(self):
        # A measured end and a nearby strip with two rows falling just
        # outside the voxelized owner's envelope.
        x, y = np.meshgrid(np.arange(.20, .39, .02), np.arange(6) * .08)
        self.edge = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        self.middle = self.edge - [.30, 0., 0.]
        full = self.edge.copy()
        full[full[:, 1] > .30, 2] += .075
        self.owner = surface(full)
        current = full.copy()
        current[:, 2] -= .015
        box = Box(np.array([.3, .2, 0.]), np.array([.2, .4, .08]), 0.)
        self.observation = SimpleNamespace(box=box)
        self.measured = surface(current)

    def check(self, current, *, owner=None, partial=False):
        obs = SimpleNamespace(box=replace(self.observation.box, partial=partial))
        last = SimpleNamespace(observation=obs, surface=current) if current else None
        peer = SimpleNamespace(hits=5, surface=owner or self.owner, last_view=last)
        return _edge_limit(self.edge, self.edge[:, 0], self.middle, [peer], .8, .025)

    def test_independent_full_measurement_only_complements_a_strong_owner(self):
        self.assertIsNotNone(self.check(self.measured))
        self.assertIsNone(self.check(None))
        self.assertIsNone(self.check(self.measured, partial=True))
        self.assertIsNone(self.check(surface(self.measured.xyz + [0., 0., .25])))
        self.assertIsNone(self.check(replace(self.measured, measured=np.zeros(len(self.edge), bool))))
        self.assertIsNone(self.check(self.measured, owner=surface(self.owner.xyz + [0., 0., .08])))
