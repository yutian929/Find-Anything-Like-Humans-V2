"""Reobserving an occluded object must not promote its visible strip to a new ID."""
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.consolidation import Consolidator
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _projections, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker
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
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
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
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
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

    def test_repeated_clipped_strip_does_not_outvote_later_whole_panel(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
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
