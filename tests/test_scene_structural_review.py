"""Only remove background copies with joint evidence and detached points seen through."""

from collections import Counter
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

from test_instance_tracking import front_view
from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import FaceMotion, PlanarFace
from falhv2.map_maintainer.object_map.instance_mapping.mapping.structural_review import (
    STRUCTURE_REASON, structural_checks, structural_refit,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, TrackerConfig, _Surface


def surface(xyz):
    return _Surface(xyz, np.zeros_like(xyz, np.uint8), np.ones(len(xyz), bool))


def upright(key, base, near):
    size = np.array([.44, .38, .32]) if base else np.array([.54, .50, 1.8])
    center = np.array([6., 0., .16 if base else 1.22])
    if near:
        center += [.24, -.22, .01]
    box = Box(center, size, 0.)
    xyz = np.random.default_rng(key % 2).uniform(-.5, .5, (400, 3)) * size + center
    view = _views(front_view(1, (-.2, .2), (.3, .7)), TrackerConfig())[0]
    view.observer = np.array([3.7 if near else 0., 0., 1.5])
    return Track(key, box, surface(xyz), 20 if near else 1, 40 if near else 60, view,
                 global_id=key, state="occluded", hits=12, anchor=box,
                 labels=Counter({"holder" if base else "upright": 12}),
                 semantic_feature=np.array([1., 0.]))


class RepeatedGroup(unittest.TestCase):
    def setUp(self):
        self.pairs = [upright(1, False, False), upright(2, True, False),
                      upright(3, False, True), upright(4, True, True)]

    def check(self, separate=lambda a, b: False):
        return structural_checks(self.pairs, 61, separate)

    def test_shared_translation_prefers_close_measurements_reversibly(self):
        self.assertEqual(self.check(), {1: STRUCTURE_REASON, 2: STRUCTURE_REASON})
        self.pairs[0].box_review_reason = self.pairs[1].box_review_reason = STRUCTURE_REASON
        self.assertEqual(self.check(), {1: STRUCTURE_REASON, 2: STRUCTURE_REASON})
        self.assertEqual(self.check(lambda a, b: a.global_id == 2), {})
        self.pairs[3].state = "absent"
        self.assertEqual(self.check(), {})

    def test_ambiguous_pairs_do_not_remove_either_track(self):
        self.pairs.append(replace(self.pairs[2], global_id=5, local_track_id=5))
        self.assertEqual(self.check(), {})

    def test_neighbouring_similar_objects_need_a_second_anchor_and_distinct_visits(self):
        self.assertEqual(structural_checks(self.pairs[:-1], 61, lambda a, b: False), {})
        near = self.pairs[-1]
        for bad in (replace(near, first_seen_ns=1), replace(near, last_seen_ns=60),
                    replace(near, last_motion_ns=28), replace(near, semantic_feature=np.array([0., 1.])),
                    replace(near, surface=surface(near.xyz + [.25, .12, .30])),
                    replace(near, last_view=replace(near.last_view, observer=np.array([.2, 0., 1.5])))):
            self.pairs[-1] = bad
            self.assertEqual(self.check(), {})


class SharedBody(unittest.TestCase):
    def setUp(self):
        initial = upright(1, False, False)
        self.far = upright(2, True, False)
        self.body = upright(3, False, True)
        self.near = upright(4, True, True)
        self.body.first_seen_ns = 1
        self.body.last_seen_ns = 65
        self.body.last_view = replace(initial.last_view, surface=initial.surface, observer=np.array([0., 0., 1.5]))
        self.far.reference_views = [(0, -1, 0, 5, 1.)] * 3
        self.near.reference_views = [(0, -2, 0, 3, 1.)] * 3
        self.body.reference_views = [(0, 0, 0, d, 1.) for d in (3, 5)] * 3

    def check(self, body, separate=lambda a, b: False):
        return structural_checks([body, self.far, self.near], 66, separate)

    def test_only_the_far_base_is_withheld(self):
        self.assertEqual(self.check(self.body), {2: STRUCTURE_REASON})
        self.assertEqual(self.check(self.body, lambda a, b: True), {})
        self.far.state = "present"
        self.assertEqual(self.check(self.body), {})

    def test_biased_fused_box_needs_two_consistent_recent_views(self):
        for base in (self.far, self.near):
            base.last_view = replace(base.last_view, surface=base.surface,
                                     observation=replace(base.last_view.observation, box=base.box))
        self.far.box = replace(self.far.box, center=self.far.box.center + [0., .15, 0.])
        self.assertEqual(self.check(self.body), {2: STRUCTURE_REASON})
        self.near.last_view = replace(self.near.last_view, surface=surface(self.near.xyz + [.26, 0., 0.]))
        self.assertEqual(self.check(self.body), {})

    def test_nearby_bases_need_both_pose_history_and_a_matching_foot_shift(self):
        for changed in (replace(self.body, reference_views=[]),
                        replace(self.body, reference_views=self.body.reference_views[:1]),
                        replace(self.body, last_view=replace(self.body.last_view, surface=self.body.surface)),
                        replace(self.body, last_motion_ns=30)):
            self.assertEqual(self.check(changed), {})


class DetachedCluster(unittest.TestCase):
    def setUp(self):
        self.frame = front_view(6, (-.30, .30), (.12, 1.50), distance=2.9)
        view = _views(self.frame, TrackerConfig())[0]
        ghost = np.column_stack((np.full(16, 2.), np.zeros(16), np.linspace(.5, 1., 16)))
        cloud = surface(np.vstack((view.surface.xyz, ghost)))
        box = _fit_box(cloud, 0., False)
        face = PlanarFace(box, box.center, np.array([1., 0., 0.]), box.size[0], box.size[2])
        self.track = Track(1, box, cloud, 1, self.frame.stamp_ns, view, global_id=1, state="present",
                           hits=6, anchor=box, articulation=FaceMotion(face), face_checked_anchor=box)

    def test_weak_ray_evidence_can_correct_only_the_fit(self):
        track = self.track
        cloud = track.last_view.surface
        # A tiny island is separated from the measured face on both axes.
        xyz = np.repeat(cloud.xyz, 4, axis=0)
        island = np.array([[2., -.65, z] for z in np.linspace(.45, 1., 5)])
        track.surface = surface(np.vstack((xyz, island)))
        old = track.anchor = track.box = Box(np.array([2.45, -.15, .78]), np.array([.9, .95, 1.4]), 0.)
        points = track.surface
        module = structural_refit.__module__
        with patch(module + "._free_space", return_value=np.array([0, 1])), \
                patch(module + ".corroborated_rows", return_value=np.array([0, 1])):
            self.assertTrue(structural_refit(track, self.frame))
        self.assertIs(track.surface, points)
        self.assertIs(track.anchor, old)
        self.assertLess(track.box.size[0], .05)
        self.assertIsNotNone(track.articulation)

    def test_latest_free_rays_remove_only_the_small_island(self):
        track = self.track
        self.assertTrue(structural_refit(track, self.frame))
        np.testing.assert_array_equal(track.xyz, track.last_view.surface.xyz)
        self.assertLess(track.box.size[0], .05)
        self.assertIs(track.anchor, track.box)
        self.assertIsNone(track.articulation)
        self.assertIsNone(track.face_checked_anchor)
        self.assertEqual(track.box_fitted_revision, track.geometry_revision)
        self.assertFalse(structural_refit(track, self.frame))

    def test_holes_occlusion_conflicting_depth_and_verified_panels_are_retained(self):
        f = self.frame
        for blocked in (replace(f, raw_depth=np.zeros_like(f.raw_depth)),
                        replace(f, raw_depth=np.full_like(f.raw_depth, 1.8)),
                        replace(f, depth_hint=np.full_like(f.raw_depth, 2.)),
                        replace(f, person_mask=np.ones_like(f.raw_depth, bool))):
            self.assertFalse(structural_refit(self.track, blocked))
        self.track.articulation.verified = True
        self.assertFalse(structural_refit(self.track, self.frame))


class ClippedPanel(unittest.TestCase):
    @staticmethod
    def panel(key, width, distance, partial):
        frame = front_view(key, width, (.15, 1.55), distance=distance, partial=partial)
        view = _views(frame, TrackerConfig())[0]
        return Track(key, view.observation.box, view.surface, 1, frame.stamp_ns, view,
                     global_id=key, state="out_of_view", hits=14, labels=Counter({"panel": 14}),
                     semantic_feature=np.array([1., 0.]))

    def test_only_a_covered_clipped_strip_is_a_copy(self):
        panel = self.panel(2, (-.70, .70), 2., False)
        strip = self.panel(1, (-.25, .15), 2., True)
        beside = self.panel(3, (.65, 1.05), 2., True)
        behind = self.panel(4, (-.25, .15), 2.20, True)
        tracks = [strip, panel, beside, behind]
        self.assertEqual(structural_checks(tracks, 6_000_000_000, lambda a, b: False), {1: STRUCTURE_REASON})
        self.assertEqual(structural_checks(tracks, 6_000_000_000, lambda a, b: True), {})
        # The historical panel alone cannot justify hiding its neighbour.
        panel.last_view = beside.last_view
        self.assertEqual(structural_checks(tracks, 6_000_000_000, lambda a, b: False), {})
