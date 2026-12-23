"""A split upright sheet needs a repeated measured bridge before its IDs are joined."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.sheet_fragments import SheetFragments
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import (
    Track, TrackerConfig, Update, _Surface, _View,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker


NOW = 10_000_000_000
CONFIG = TrackerConfig(complement_views=True, refresh_surfaces=True)


def sheet(start, end, depth=0., gap=None, step=None, height=0.):
    x, z = np.meshgrid(np.arange(start, end + .005, .035), np.arange(.55, 1.95, .045))
    xyz = np.column_stack((x.ravel(), np.full(x.size, depth), z.ravel() + height))
    if gap:
        xyz = xyz[(xyz[:, 0] <= gap[0]) | (xyz[:, 0] >= gap[1])]
    if step:
        xyz[xyz[:, 0] < step[0], 1] += step[1]
    return _Surface(xyz, np.full_like(xyz, 160, dtype=np.uint8), np.ones(len(xyz), bool))


def view(points, x=.0, partial=True):
    observation = SimpleNamespace(box=_fit_box(points, 0., partial), local_id=8)
    return _View(observation, points, np.ones(1, bool), np.array([1., 0.]), np.array([x, -2., 1.4]))


def track(i, points, active, clip=None):
    last = view(clip or points)
    return Track(i, _fit_box(points, 0., not active), points, 1, NOW if active else 1,
                 last, global_id=i, hits=8, state="present" if active else "unknown",
                 semantic_feature=last.feature)


class SheetFragmentsTest(unittest.TestCase):
    def setUp(self):
        self.full = sheet(-.40, 1.20)
        self.body = track(1, sheet(0., 1.20), True, self.full)
        self.piece = track(2, sheet(-.40, .07), False)

    def joins(self, body, piece, *, separate=False, delta=.2, other=None):
        review = SheetFragments()
        pairs = []
        for k in range(2):
            last = replace(body.last_view, observer=np.array([k * delta, -2., 1.4]))
            current = replace(body, last_view=last, last_seen_ns=NOW + k)
            tracks = [current, piece] + ([replace(other, last_view=last, last_seen_ns=NOW+k)] if other else [])
            pairs.extend(review.joins(tracks, NOW + k, lambda *_: separate, CONFIG))
        return pairs

    def test_repeated_clip_changes_geometry_and_preserves_alias(self):
        tracker = MapTracker(CONFIG)
        body, piece = self.body, self.piece
        tracker.tracks.update({1: body, 2: piece})
        update = Update()
        frame = SimpleNamespace(stamp_ns=NOW, T_map_camera=np.eye(4))
        tracker._join_revisits(frame, {}, update)
        self.assertIn(2, tracker.tracks)
        frame.stamp_ns += 1
        body.last_seen_ns = frame.stamp_ns
        body.last_view = view(self.full, .2)
        tracker._join_revisits(frame, {}, update)
        self.assertNotIn(2, tracker.tracks)
        self.assertEqual(tracker.aliases[piece.key], body.key)
        self.assertGreater(body.box.size[0], 1.50)
        self.assertGreater((body.xyz[:, 0] < -.2).sum(), 50)
        self.assertTrue(update.events[-1]["sheet_join"])

    def test_pose_repetition_conflict_and_ambiguous_owner_do_not_join(self):
        a, b = self.body, self.piece
        self.assertFalse(self.joins(a, b, delta=0.))
        self.assertFalse(self.joins(a, b, separate=True))
        self.assertFalse(self.joins(replace(a, registration_pending=True), b))
        self.assertFalse(self.joins(a, replace(b, registration_pending=True)))
        self.assertFalse(self.joins(a, b, other=replace(a, local_track_id=3, global_id=3)))

    def test_parallel_neighbours_with_depth_or_lateral_break_do_not_join(self):
        a = track(1, sheet(.02, 1.20), True, sheet(-.45, 1.20, gap=(-.14, .02)))
        b = track(2, sheet(-.45, -.14), False)
        self.assertFalse(self.joins(a, b))
        a.last_view = view(sheet(-.45, 1.20, step=(.02, .14)))
        self.assertFalse(self.joins(a, track(2, sheet(-.45, .02, depth=.14), False)))

    def test_motion_support_incompatible_features_and_stacked_sheet_veto(self):
        b = self.piece
        for bad in (replace(b, last_motion_ns=1), replace(b, support=object()),
                    replace(b, articulation=SimpleNamespace(whole=True, side=1)),
                    replace(b, negative_hits=1), replace(b, box_review_reason="unresolved"),
                    replace(b, semantic_feature=np.array([.1, .9])), track(2, sheet(-.40, .07, height=1.), False)):
            self.assertFalse(self.joins(self.body, bad))

    def test_extra_clip_requires_enlarged_owner_and_high_confidence_inside(self):
        body = track(1, sheet(-.4, 1.2, gap=(.72, 1.06)), True)
        body.state = "unknown"
        piece = track(2, sheet(.73, 1.05), False)

        def check(owner, fragment, feature):
            review = SheetFragments()
            joins = []
            for i in range(2):
                clip = replace(view(self.full, i * .2), feature=np.array(feature))
                joins.extend(review.joins([owner, fragment], NOW + 10 + i, lambda *_: False, CONFIG, [clip]))
            return joins

        self.assertFalse(check(body, piece, [1., 0.]))
        body.combined_span = body.box.diagonal
        self.assertEqual(len(check(body, piece, [1., 0.])), 1)
        self.assertFalse(check(body, piece, [.80, .6]))
        self.assertFalse(check(body, track(2, sheet(1., 1.4), False), [1., 0.]))
