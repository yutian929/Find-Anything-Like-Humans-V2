"""Reobserving an occluded object must not promote its visible strip to a new ID."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.consolidation import Consolidator
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _projections, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import FRAGMENT_REASON, publication_checks
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, _Surface, _View
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import restore_track, track_arrays, track_record
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation


def panel(index, width=0.72, distance=2.0, color=120, label="cabinet", sensor=True):
    pose = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, .8], [0, 0, 0, 1]], dtype=float)
    K = np.array([[200, 0, 100], [0, 200, 100], [0, 0, 1]], dtype=float)
    raw = np.full((200, 200), distance if sensor else 0., dtype=np.float32)
    y, z = np.meshgrid(np.arange(0, width, .03) - .36, np.arange(.20, 1.40, .03))
    xyz = np.column_stack((np.full(y.size, distance), y.ravel(), z.ravel()))
    points = (xyz - pose[:3, 3]) @ pose[:3, :3]
    u, v = np.rint(points @ K[:2].T / points[:, 2:]).astype(int).T
    box = Box((xyz.min(axis=0) + xyz.max(axis=0)) / 2, np.maximum(np.ptp(xyz, axis=0), .01), 0.)
    obs = Observation(1, label, .95, box, xyz, np.full(xyz.shape, color, np.uint8),
                      200 * v + u, (u.min(), v.min(), u.max() + 1, v.max() + 1))
    return Frame(index, index, (index + 1) * 250_000_000, K, pose, None, raw, None, [obs])


class FragmentTests(unittest.TestCase):
    def setUp(self):
        self.tracker = MapTracker()
        for i in range(7):
            self.tracker.update(panel(i))
        self.parent = self.tracker.tracks[1]

    def reconcile(self, tracks, **kw):
        frame = panel(20, width=.12, **kw)
        views = _views(frame, self.tracker.config)
        self.assertEqual(len(views), 1)
        return Consolidator().review(frame, views, tracks, _projections(tracks, frame), {}, None)

    def test_long_strip_reuses_identity_without_shrinking_body(self):
        self.assertIs(self.reconcile([self.parent]).redirected[0], self.parent)
        before = self.parent.xyz.copy()
        for i in range(20, 25):
            update = self.tracker.update(panel(i, width=.12))
            self.assertEqual(update.assignments, {1: "G1"})
        np.testing.assert_allclose(np.ptp(self.parent.xyz, axis=0), np.ptp(before, axis=0))

    def test_offset_panel_missing_depth_or_different_appearance(self):
        for kwargs in (dict(distance=1.967), dict(color=200), dict(label="poster"), dict(sensor=False)):
            with self.subTest(**kwargs):
                self.assertFalse(self.reconcile([self.parent], **kwargs).redirected)

    def test_ambiguous_parent_is_not_chosen(self):
        other = replace(self.parent, global_id=2, local_track_id=2)
        self.assertFalse(self.reconcile([self.parent, other]).redirected)

    def test_fragment_confirmed_before_full_revisit_is_reversibly_withheld(self):
        tracker = MapTracker()
        for i in range(4):
            tracker.update(panel(i, width=.12))
        old = replace(tracker.tracks[1], global_id=2, local_track_id=2, state='unknown')
        parent = replace(self.parent, hits=20, last_seen_ns=3_000_000_000)
        tracker.tracks = {1: parent, 2: old}
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import Update
        frame = panel(14)
        tracker.review_published_boxes(frame, Update())
        self.assertEqual(old.box_review_reason, 'reobserved_fragment')
        self.assertIsNone(parent.box_review_reason)
        old.state = 'present'
        tracker.review_published_boxes(frame, Update())
        self.assertIsNone(old.box_review_reason)
        old.state = 'unknown'
        old.last_seen_ns = parent.last_seen_ns
        tracker.review_published_boxes(panel(18), Update())
        self.assertIsNone(old.box_review_reason)

    def test_fragment_plane_with_sensor_jitter_vs_parallel_neighbor(self):
        parent = replace(self.parent, hits=20, last_seen_ns=3_000_000_000)
        for depth, expected in [(2.005, True), (2.033, False)]:
            tracker = MapTracker()
            for i in range(4):
                tracker.update(panel(i, width=.12, distance=depth))
            old = replace(tracker.tracks[1], global_id=2, local_track_id=2, state='unknown')
            with self.subTest(depth=depth):
                self.assertEqual(2 in publication_checks([parent, old], 4_000_000_000), expected)

    def test_complete_small_item_does_not_take_over_a_clipped_cabinet(self):
        from test_instance_tracking import capture, observation
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import TrackerConfig
        tracker = MapTracker(TrackerConfig(guard_part_identity=True))
        cabinet = replace(observation(1, 0., width=.65, partial=True), label='cabinet')
        for i in range(5):
            tracker.update(capture(i, [cabinet], 2.))
        parent = tracker.tracks[1]
        self.assertTrue(parent.anchor.partial)
        item = replace(observation(2, .08, width=.09), label='socket')
        for i in range(5, 9):
            result = tracker.update(capture(i, [item], 2.))
            self.assertNotEqual(result.assignments.get(2), parent.key)
        self.assertEqual(parent.label, 'cabinet')
        self.assertEqual(parent.hits, 5)

    def test_provisional_panel_is_not_proof_of_independent_motion(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import FaceMotion
        tracker = MapTracker()
        for i in range(4):
            tracker.update(panel(i, width=.12))
        old = replace(tracker.tracks[1], global_id=2, local_track_id=2, state='unknown',
                      articulation=FaceMotion(None))
        parent = replace(self.parent, hits=20, last_seen_ns=3_000_000_000)
        self.assertIn(2, publication_checks([parent, old], 4_000_000_000))
        for change in (dict(verified=True), dict(side=1), dict(angle=.5), dict(pending=object(), pending_ns=3_700_000_000)):
            old.articulation = FaceMotion(None, **change)
            self.assertNotIn(2, publication_checks([parent, old], 4_000_000_000))

        self.assertIn(2, publication_checks([parent, old], 6_000_000_000))
        self.assertNotIn(2, publication_checks([parent, old], 6_000_000_000, motion_gap_s=3.))

    def test_moving_fragment_or_reference_panel_cannot_exclude_another_track(self):
        stamp = 6_000_000_000
        for width, expected in ((.12, FRAGMENT_REASON), (.72, 'overlapping_panel')):
            tracker = MapTracker()
            for i in range(4):
                tracker.update(panel(i, width=width))
            old = replace(tracker.tracks[1], global_id=2, local_track_id=2, state="unknown")
            parent = replace(self.parent, hits=20 if width < .2 else 7, state="present",
                             last_seen_ns=stamp)
            old.semantic_feature = parent.semantic_feature = np.array([1., 0.])
            self.assertEqual(publication_checks([parent, old], stamp), {2: expected})
            for field in ("pending_move", "replacement", "last_motion_ns"):
                for track in (parent, old):
                    value = track.last_seen_ns if field == "last_motion_ns" else object()
                    with self.subTest(width=width, field=field, track=track.global_id):
                        modified = replace(track, **{field: value})
                        pair = [modified if t is track else t for t in (parent, old)]
                        self.assertFalse(publication_checks(pair, stamp))

    def test_repeated_clipped_strip_does_not_outvote_later_whole_panel(self):
        tracker = MapTracker()
        for i in range(4):
            tracker.update(panel(i, width=.12))
        old = replace(tracker.tracks[1], global_id=2, local_track_id=2, state='unknown', hits=40)
        parent = replace(self.parent, hits=36, last_seen_ns=3_000_000_000)
        self.assertNotIn(2, publication_checks([parent, old], 4_000_000_000))
        old.box = replace(old.box, partial=True)
        self.assertIn(2, publication_checks([parent, old], 4_000_000_000))
        parent.box = replace(parent.box, partial=True)
        self.assertNotIn(2, publication_checks([parent, old], 4_000_000_000))


class RepeatedSurfaceTests(unittest.TestCase):
    stamp = 8_000_000_000

    @staticmethod
    def body(key, points, label="pot", hits=30, color=90):
        box = Box((points.min(0) + points.max(0))/2, np.ptp(points, axis=0), 0.)
        colors = np.full_like(points, color, dtype=np.uint8)
        surface = _Surface(points, colors, np.ones(len(points), dtype=bool))
        observation = Observation(1, label, .9, box, points, colors, np.arange(len(points)), (0, 0, 32, 32))
        feature = np.array([1., 0.])
        view = _View(observation, surface, np.empty(0, bool), feature, np.array([0., 0., 1.]))
        return Track(key, box, surface, 1, 3_000_000_000, view, global_id=key, state="occluded",
                     labels=Counter({label: hits}), hits=hits, semantic_feature=feature, features=[feature],
                     feature_priorities=[1.], feature_confidences=[.9], feature_sum=feature.copy())

    def setUp(self):
        theta, height = np.meshgrid(np.linspace(0., 2*np.pi, 40, endpoint=False), np.linspace(.1, .46, 16))
        self.points = np.c_[1. + .21*np.cos(theta.ravel()), .21*np.sin(theta.ravel()), height.ravel()]
        self.full = self.body(1, self.points)
        self.part = self.body(2, self.points[::2] + [.003, -.004, .001], hits=25)

    def test_independent_observations_veto_duplicate_suppression(self):
        tracks = [self.full, self.part]
        self.assertEqual(publication_checks(tracks, self.stamp), {2: FRAGMENT_REASON})
        self.assertEqual(publication_checks(tracks, self.stamp, separate=lambda a, b: True), {})
        self.part.box_review_reason = FRAGMENT_REASON
        self.assertEqual(publication_checks(reversed(tracks), self.stamp, separate=lambda a, b: True), {})

    def test_repeated_body_survives_reload_and_does_not_mutate_parent(self):
        tracks = [self.part, self.full]
        expected = {2: FRAGMENT_REASON}
        self.assertEqual(publication_checks(tracks, self.stamp), expected)
        self.part.box_review_reason = FRAGMENT_REASON
        restored = [restore_track(t.local_track_id, t.global_id, track_record(t), track_arrays(t)) for t in tracks]
        self.assertEqual(publication_checks(reversed(restored), self.stamp), expected)
        np.testing.assert_array_equal(restored[1].xyz, self.points)
        self.assertEqual(publication_checks(tracks, self.stamp, check_panels=False), {})
        self.part.state = "present"
        self.assertEqual(publication_checks(tracks, self.stamp), {})

    def test_offset_different_color_motion_or_unmeasured_returns(self):
        for candidate in (self.body(2, self.part.xyz + [.29, 0., 0.]),
                          self.body(2, self.part.xyz, color=200),
                          replace(self.part, state="moving"),
                          replace(self.part, pending_move=(self.part.last_view, self.stamp)),
                          replace(self.part, last_motion_ns=2_000_000_000),
                          replace(self.part, semantic_feature=np.array([0., 1.])),
                          replace(self.part, surface=replace(self.part.surface, measured=np.zeros(len(self.part.xyz), bool)))):
            self.assertEqual(publication_checks([candidate, self.full], self.stamp), {})

    def test_cached_evidence_expires_with_geometry(self):
        self.assertIn(2, publication_checks([self.full, self.part], self.stamp))
        self.full.surface = replace(self.full.surface, xyz=self.full.xyz + [.29, 0., 0.])
        self.assertFalse(publication_checks([self.full, self.part], self.stamp))

    def test_nested_view_needs_shared_identity_and_unique_parent(self):
        head = self.body(2, self.points + [0., 0., .9], label="ball", hits=16)
        post = self.points.copy()
        post[:, 2] *= 2.
        full = self.body(1, np.vstack((head.xyz, post)), label="floor fan")
        self.assertFalse(publication_checks([head, full], self.stamp))
        head.labels["fan"] = 4
        full.labels["fan"] = 6
        self.assertIn(2, publication_checks([head, full], self.stamp))
        other = replace(full, global_id=3, local_track_id=3, state="present")
        self.assertFalse(publication_checks([head, full, other], self.stamp))

    def test_partly_visible_top_matches_despite_lower_density_and_backlighting(self):
        # A close-up of the object's upper half contains more points than the
        # later view of the entire object. Their absolute brightness differs.
        whole = self.body(1, self.points * [1., 1., 2.], color=110)
        clipped = self.body(2, self.points + [0., 0., .46], color=200)
        clipped.box = replace(clipped.box, partial=True)
        clipped.last_seen_ns += 500_000_000
        self.assertEqual(publication_checks([whole, clipped], self.stamp), {2: FRAGMENT_REASON})
        # A same-height neighbour with only edge contact must stay separate.
        neighbour = self.body(3, whole.xyz + [.38, 0., 0.], color=110)
        self.assertFalse(publication_checks([neighbour, clipped], self.stamp))
        # The top edge itself must agree, even where the sides coincide.
        raised = self.body(4, whole.xyz + [0., 0., .14], color=110)
        self.assertFalse(publication_checks([raised, clipped], self.stamp))
        clipped.last_seen_ns = whole.last_seen_ns
        self.assertFalse(publication_checks([whole, clipped], self.stamp))

    def test_separately_detected_same_class_inside_broader_mask(self):
        whole = self.body(1, np.vstack((self.points, self.points + [0., 0., 1.])), hits=70)
        smaller = self.body(2, self.points[::2], hits=4)
        smaller.semantic_feature = np.array([.9, np.sqrt(1-.9**2)])
        self.assertEqual(smaller.last_seen_ns, whole.last_seen_ns)
        self.assertFalse(publication_checks([whole, smaller], self.stamp))

    def test_short_glimpse_does_not_depend_on_label_spelling(self):
        whole = self.body(1, np.vstack((self.points, self.points + [0., 0., 1.])), label="shrub", hits=70)
        smaller = self.body(2, self.points[::2], label="foliage", hits=4)
        self.assertFalse(publication_checks([whole, smaller], self.stamp))
        smaller.last_seen_ns += 200_000_000
        self.assertIn(2, publication_checks([whole, smaller], self.stamp))
        smaller.hits = 20
        self.assertFalse(publication_checks([whole, smaller], self.stamp))

    def test_two_present_parents_veto_even_when_one_is_sparser(self):
        self.full.state = "present"
        other = self.body(3, self.points[::3])
        other.state = "present"
        self.assertIn(2, publication_checks([self.part, self.full], self.stamp))
        self.assertFalse(publication_checks([self.part, self.full, other], self.stamp))

    def test_motion_protection_survives_reload_until_stationary_observations(self):
        self.part.last_motion_ns = self.part.last_seen_ns - 200_000_000
        record = track_record(self.part)
        arrays = track_arrays(self.part)
        restored = restore_track(2, 2, record, arrays)
        self.assertEqual(restored.last_motion_ns, self.part.last_motion_ns)
        self.assertFalse(publication_checks([restored, self.full], self.stamp))
        restored.last_seen_ns += 2_000_000_000
        self.assertIn(2, publication_checks([restored, self.full], self.stamp))
        record.pop("last_motion_ns")
        legacy = restore_track(2, 2, record, arrays)
        self.assertIsNone(legacy.last_motion_ns)

    def test_sparse_grid_keeps_boundary_matches_and_large_extent_fallback(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import _Neighbours

        # Opposite sides of a negative grid boundary can still have surfaces
        # within the same 9 cm physical neighbourhood.
        index = _Neighbours()
        left = self.body(1, self.points - [2.25, 0., 0.])
        right = self.body(2, self.points - [1.75, 0., 0.])
        distant = self.body(3, self.points + [50., 0., 0.])
        huge = self.body(4, self.points * 1000.)
        index.add(left)
        index.add(distant)
        self.assertEqual(index.nearby(right), {1})
        self.assertEqual(index.nearby(huge), {1, 3})
        index.add(huge)
        self.assertEqual(index.nearby(right), {1, 4})

    def test_sparse_repeated_class_avoids_all_pairs_and_preserves_order(self):
        from unittest.mock import patch
        from falhv2.map_maintainer.object_map.instance_mapping.mapping import publication

        tracks = [self.body(i+3, self.points + [i*3.+3., 0., 0.]) for i in range(80)]
        tracks += [self.full, self.part]
        with patch.object(publication, "_duplicate", wraps=publication._duplicate) as compare:
            self.assertEqual(publication_checks(tracks, self.stamp), {2: FRAGMENT_REASON})
            self.assertEqual(publication_checks(reversed(tracks), self.stamp), {2: FRAGMENT_REASON})
            self.assertEqual(compare.call_count, 2)

    def test_shared_mask_cannot_swallow_a_smaller_neighbour(self):
        # Partial contamination gives high surface coverage even when two
        # separate objects touch. Repeat with rotated and swapped viewpoints.
        body = (self.points - [1., 0., 0.]) * 1.6
        little = (self.points[::4] - [1., 0., 0.]) * .5 + [.45, 0., 0.]
        for angle in (0., .7, 1.6):
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            for stride in (1, 4):
                large = self.body(1, np.vstack((body, little[::stride])) @ rotation)
                for label, hits, delta in (("pot", 4, -1), ("pot", 18, 0), ("vase", 4, 1)):
                    small = self.body(2, little @ rotation, label=label, hits=hits)
                    small.last_seen_ns += delta * 500_000_000
                    with self.subTest(angle=angle, stride=stride, label=label, hits=hits):
                        self.assertFalse(publication_checks([large, small], self.stamp))
                        self.assertFalse(publication_checks([small, large], self.stamp))

    def test_grazing_interior_face_requires_later_solid_body(self):
        # A narrow view produces a slightly biased, sparsely sampled copy.
        y, z = np.meshgrid(np.linspace(-.2, .2, 16), np.linspace(.1, 1.3, 20))
        xyz = np.c_[np.zeros(y.size), y.ravel(), z.ravel()]
        old = self.body(2, xyz, hits=4)
        old.last_view = replace(old.last_view, observer=np.array([0., -2., 1.]))
        whole = self.body(1, np.vstack([xyz + [d, 0., 0.] for d in (-.1, .02, .2, .4)]
                                       + [xyz * [1., 1.6, 1.] + [.2, 0., 0.]]))
        whole.last_seen_ns += 1_000_000_000
        self.assertEqual(publication_checks([old, whole], self.stamp), {2: FRAGMENT_REASON})
        for independent in (
                replace(old, last_seen_ns=whole.last_seen_ns),
                replace(old, hits=15),
                replace(old, state='present'),
                replace(old, last_view=replace(old.last_view, observer=np.array([-2., 0., 1.])))):
            self.assertFalse(publication_checks([whole, independent], self.stamp))
        beside = replace(whole, box=replace(whole.box, center=whole.box.center + [.12, 0., 0.]))
        self.assertFalse(publication_checks([old, beside], self.stamp))


class ShadedFragmentTests(unittest.TestCase):
    """A partial edge seen in shadow may look brighter when the person leaves."""

    def setUp(self):
        rng = np.random.default_rng(49)
        xyz = rng.uniform([-.24, -.29, .1], [.24, .29, .48], (3200, 3))
        part = xyz[(xyz[:, 1] < -.15) & (xyz[:, 2] > .27)]
        self.parent = RepeatedSurfaceTests.body(10, xyz, hits=16, color=112)
        self.parent.first_seen_ns = 5_000_000_000
        self.parent.last_seen_ns = 9_000_000_000
        # Some of the first measurements end just beyond the front edge.
        part[::24, 1] = -.35
        self.piece = RepeatedSurfaceTests.body(11, part, hits=7, color=68)
        self.piece.box = replace(self.piece.box, partial=True)

    def test_spatially_covered_shaded_patch(self):
        self.assertEqual(publication_checks([self.parent, self.piece], 10_000_000_000), {11: FRAGMENT_REASON})

    def test_separate_object_or_insufficient_evidence(self):
        p = self.piece
        for change in (dict(last_seen_ns=6_000_000_000), dict(box=replace(p.box, partial=False)),
                       dict(last_motion_ns=2_000_000_000), dict(semantic_feature=np.array([.5, .85])),
                       dict(surface=replace(p.surface, xyz=p.xyz - [0., .18, 0.])),
                       dict(surface=replace(p.surface, colors=np.zeros_like(p.colors)))):
            with self.subTest(change=list(change)):
                self.assertEqual(publication_checks([self.parent, replace(p, **change)], 10_000_000_000), {})
