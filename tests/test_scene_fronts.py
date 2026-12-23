"""Reobserve the same upright front past an occluder, retaining independent doors."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.facade_review import FRONT_REASON, review_fronts, stationary_front_fit
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import Reading
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, TrackerConfig, _Surface


NOW = 12_000_000_000


def front(key, left, right, clip, yaw=.42):
    def surface(start, stop):
        rng = np.random.default_rng(key)
        xyz = rng.uniform([start, -.01, .1], [stop, .01, .85], (850, 3))
        xyz = xyz @ axes(yaw).T + [1., 2., 0.]
        return _Surface(xyz, np.full(xyz.shape, 65, np.uint8), np.ones(len(xyz), bool))
    cloud = surface(left, right)
    box = _fit_box(cloud, yaw, False)
    current = surface(*clip)
    observation = SimpleNamespace(box=_fit_box(current, yaw, True))
    view = SimpleNamespace(surface=current, observation=observation)
    t = Track(key, box, cloud, 1, NOW if key > 1 else NOW - 10**9, view, anchor=box,
              state='present' if key > 1 else 'unknown', global_id=key, hits=12,
              semantic_feature=np.array([1., 0.]), labels=Counter({'unit': 8}))
    t.articulation = SimpleNamespace(verified=key > 1, pending=Reading(0, 0., (0, 5), .99), side=0, angle=0.)
    return t


class TestFronts(TestCase):
    def setUp(self):
        self.body = front(1, -.8, .67, (-.35, .85))
        self.patch = front(2, -.45, .14, (-.42, -.14))
        self.edge = front(3, .80, 1.04, (.1, 1.04))

    def review(self, *parts, separate=lambda *_: False):
        blocked = {}
        self.result = SimpleNamespace(changed_tracks=set(), events=[])
        review_fronts([self.body, *parts], NOW, separate, TrackerConfig(), blocked, self.result)
        return blocked

    def test_verified_stationary_track_is_recoverable(self):
        t = self.patch
        self.assertEqual(self.review(t), {2: FRONT_REASON})
        t.box_review_reason = FRONT_REASON
        self.assertEqual(self.review(t), {2: FRONT_REASON})
        self.assertEqual(self.review(t, separate=lambda *_: True), {})
        t.articulation.pending = Reading(1, .27, (0, 5), .9)
        self.assertEqual(self.review(t), {})
        t.articulation.pending = None
        t.articulation.side = 1
        self.assertEqual(self.review(t), {})

    def test_partial_bridge_extends_only_with_measured_pixels(self):
        xyz = np.vstack((self.body.xyz, self.edge.last_view.surface.measured_xyz))
        self.assertEqual(self.review(self.edge), {3: FRONT_REASON})
        self.assertEqual(self.result.changed_tracks, {1})
        self.assertGreater(self.body.box.size[0], 1.75)
        self.assertLess(self.body.box.size[1], .03)
        self.assertTrue(set(map(tuple, self.body.xyz)) <= set(map(tuple, xyz)))
        self.assertTrue(self.edge.articulation.verified)
        self.assertEqual(self.review(self.edge), {3: FRONT_REASON})
        self.assertFalse(self.result.changed_tracks)

    def test_gap_different_label_and_ambiguous_parents(self):
        self.assertFalse(self.review(front(4, .82, 1.10, (.83, 1.05))))
        self.assertFalse(self.review(replace(self.patch, labels=Counter({'other': 10}))))
        self.assertFalse(self.review(self.patch, replace(self.body, global_id=5)))
        self.assertFalse(self.review(replace(self.patch, last_motion_ns=NOW - 200)))
        self.assertFalse(self.review(replace(self.patch, last_seen_ns=self.body.last_seen_ns)))

    def test_missing_depth_and_noncontinuous_bridge_do_not_join(self):
        for missing in (True, False):
            view = self.edge.last_view
            xyz = view.surface.xyz
            keep = np.abs((xyz - [1., 2., 0.]) @ axes(.42)[:, 0] - .65) > .13
            if missing:
                surface = replace(view.surface, measured=np.zeros(len(xyz), bool))
            else:
                surface = _Surface(xyz[keep], view.surface.colors[keep], view.surface.measured[keep])
            self.assertFalse(self.review(replace(self.edge, last_view=replace_view(view, surface))))
            self.assertFalse(self.result.changed_tracks)


def replace_view(view, surface):
    return SimpleNamespace(surface=surface, observation=view.observation)


class FrontHeading(TestCase):
    def test_closed_planar_fit_retains_hinge_and_anchor(self):
        track = front(3, -.51, .51, (-.48, .51))
        track.surface.xyz[:, 2] *= 2
        track.anchor = track.box = _fit_box(track.surface, .65, False)
        motion = track.articulation
        motion.face = SimpleNamespace(tangent=axes(.65)[:, 0])
        fitted = stationary_front_fit(track)
        self.assertLess(fitted.size[1], .04)
        self.assertGreater(fitted.size[0], .9)
        self.assertIs(motion, track.articulation)
        self.assertEqual(track.anchor.yaw, .65)
        motion.pending = Reading(1, .21, (0, 5), .9)
        self.assertIsNone(stationary_front_fit(track))

    def test_side_return_is_not_a_flat_panel(self):
        track = front(3, -.51, .51, (-.48, .51))
        track.surface.xyz[:, 2] *= 2
        track.surface.xyz[::3] += axes(.42)[:, 1] * .23
        track.anchor = track.box = _fit_box(track.surface, .65, False)
        track.articulation.face = SimpleNamespace(tangent=axes(.65)[:, 0])
        self.assertIsNone(stationary_front_fit(track))
