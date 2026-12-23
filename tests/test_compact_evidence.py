"""Protect compact identities using measured correspondences independent of class labels."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.compact_evidence import (
    continued_neighbours, displaced_neighbours, hold_unreliable_depth,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, _Surface, _View


def measurement(x, y, height, length=.08):
    a, b, c = np.meshgrid(np.linspace(-.04, .04, 3), np.linspace(-length/2, length/2, 7),
                           np.linspace(0., height, 9))
    xyz = np.column_stack((a.flatten() + x, b.flatten() + y, c.flatten()))
    box = Box(np.array([x, y, height/2]), np.array([.08, length, height]), 0.)
    colors = np.full(xyz.shape, 120, np.uint8)
    surface = _Surface(xyz, colors, np.ones(len(xyz), bool))
    observation = Observation(1, 'generic', .9, box, xyz, colors, np.arange(len(xyz)), (5, 6, 15, 25))
    return _View(observation, surface, np.ones(1, bool), np.array([1., 0.]),
                 np.zeros(3), np.array([0., 1., 0.]))


def confirmed(key, view):
    return Track(key, view.observation.box, view.surface, 1, 9, view, global_id=key,
                 state='present', hits=15)


class CompactEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.body = confirmed(1, measurement(.12, 2., .24))
        self.detail = confirmed(2, measurement(0., 2., .10))
        self.views = [measurement(.10, 2.08, .10), measurement(.22, 2.08, .24)]
        self.frame = SimpleNamespace(person_mask=None)

    def test_unique_pair_corrects_a_conflicting_height(self):
        body, detail = self.body, self.detail
        matches = {0: body}
        fixed = dict(displaced_neighbours([body, detail], matches, set(), self.views, self.frame))
        self.assertIs(fixed[0], detail)
        self.assertIs(fixed[1], body)
        self.assertIs(matches[0], body)

    def test_ambiguity_motion_restore_and_weak_evidence_abstain(self):
        body, detail = self.body, self.detail
        for other in (replace(detail, state='moving'), replace(detail, last_motion_ns=8),
                      replace(detail, pending_move=(None, 1)), replace(detail, last_view=None),
                      replace(detail, resume_pending=True),
                      replace(detail, last_view=measurement(.1, 2., .20))):
            self.assertFalse(list(displaced_neighbours([body, other], {0: body}, set(), self.views, self.frame)))
        for tracks, views, deferred in (
            ([body], self.views, set()), ([body, detail], self.views, {1}),
            ([body, detail], self.views[:1], set()),
            ([body, detail], self.views + self.views[1:], set()),
            ([body, detail], [self.views[0], measurement(.12, 2.14, .24)], set()),
            ([body, detail], [self.views[0], replace(self.views[1], feature=np.array([0., 1.]))], set()),
        ):
            self.assertFalse(list(displaced_neighbours(tracks, {0: body}, deferred, views, self.frame)))
        self.frame.person_mask = np.ones((480, 640), bool)
        self.assertFalse(list(displaced_neighbours([body, detail], {0: body}, set(), self.views, self.frame)))

    def test_range_stretch_does_not_replace_an_established_surface(self):
        current = measurement(.22, 2., .20, length=.21)
        self.assertTrue(hold_unreliable_depth(self.body, current))
        self.assertFalse(hold_unreliable_depth(self.body, self.views[1]))
        self.assertFalse(hold_unreliable_depth(self.body, measurement(.12, 2., .22, length=.21)))
        for other in (replace(self.body, hits=3), replace(self.body, last_view=None),
                      replace(self.body, state='moving'), replace(self.body, last_motion_ns=8),
                      replace(self.body, pending_move=(None, 1)), replace(self.body, settling_geometry=True)):
            self.assertFalse(hold_unreliable_depth(other, current))

    def test_shift_requires_two_independent_landmarks(self):
        left = confirmed(3, measurement(-.50, 2., .22))
        right = confirmed(4, measurement(.80, 2., .22))
        views = [measurement(-.38, 2., .22), measurement(.92, 2., .22),
                 measurement(.24, 2., .24)]
        frame = SimpleNamespace(stamp_ns=10, person_mask=None)
        tracks = [left, right, self.body]
        matches = {0: left, 1: right}
        recovered = continued_neighbours(tracks, matches, set(), views, frame, 9)
        self.assertEqual(len(recovered), 1)
        self.assertIs(recovered[0][1], self.body)
        self.assertEqual(recovered[0][0], 2)
        for other, deferred, stamp in (({0: left}, set(), 9), (matches, {2}, 9), (matches, set(), 8)):
            self.assertFalse(continued_neighbours(tracks, other, deferred, views, frame, stamp))
        duplicate = replace(left, local_track_id=5, global_id=5)
        nearby = [views[0], views[0], views[2]]
        self.assertFalse(continued_neighbours([left, duplicate, self.body], {0: left, 1: duplicate},
                                              set(), nearby, frame, 9))
        views[0] = measurement(-.50, 2., .22)
        self.assertFalse(continued_neighbours(tracks, matches, set(), views, frame, 9))

    def test_continuation_uses_a_recent_nearby_view_after_the_shift(self):
        previous = measurement(.24, 2., .24)
        body = replace(self.body, last_view=previous)
        views = [measurement(.25, 2., .24)]
        frame = SimpleNamespace(stamp_ns=10, person_mask=None)
        self.assertEqual(len(continued_neighbours([body], {}, set(), views, frame, 9)), 1)
        self.assertFalse(continued_neighbours([body], {}, set(), views*2, frame, 9))
        frame.stamp_ns = 3_000_000_000
        self.assertFalse(continued_neighbours([body], {}, set(), views, frame, 9))
