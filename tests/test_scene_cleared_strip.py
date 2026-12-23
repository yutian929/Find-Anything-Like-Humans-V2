"""Reversible review of thin fragments with independent current depth evidence."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.cleared_strip import (
    ClearedStripReview, STRIP_REASON,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import (
    MapTracker, Track, TrackerConfig, Update, _Surface, _View,
)
from falhv2.map_maintainer.object_map.instance_mapping.models import Box


def pair(start=.22):
    def track(key, spans, center, count, limits, hits):
        rng = np.random.default_rng(key)
        points = rng.uniform([limits[0], .28, .10], [limits[1], .32, 1.40], size=(count, 3))
        yaw = .42
        points = points @ axes(yaw).T
        surface = _Surface(points, np.full_like(points, 130), np.ones(count, bool))
        box = Box(axes(yaw) @ center, np.array(spans), yaw)
        view = _View(SimpleNamespace(box=box), surface, np.zeros(1, bool), None, np.zeros(3))
        return Track(key, box, surface, 0, 1, view,
                     global_id=key, hits=hits, state="unknown", anchor=box,
                     semantic_feature=np.array([1., 0.]))

    body = track(1, [.60, .60, 1.30], [0., 0., .75], 1200, (-.30, .30), 26)
    strip = track(2, [.28, .07, 1.30], [start + .14, .30, .75], 300, (start, start + .28), 3)
    return body, strip


def depth(**changes):
    evidence = dict(evidence="partial_clearance", projected=278, valid=270, farther=195, nearer=3, same=53)
    return {**evidence, **changes}


def frame(step):
    return SimpleNamespace(stamp_ns=int(step * 1.e9))


class ClearedStripTests(TestCase):
    def test_two_fresh_views_only_withhold_the_strip_and_positive_depth_restores(self):
        body, strip = pair()
        old_box, old_points = body.box, body.xyz.copy()
        tracker = MapTracker(TrackerConfig(refresh_surfaces=True))
        tracker.tracks = {1: body, 2: strip}
        strip.presence = depth()
        tracker.review_published_boxes(frame(1), Update())
        self.assertIsNone(strip.box_review_reason)
        tracker.review_published_boxes(frame(1.5), Update())  # same cached presence
        self.assertIsNone(strip.box_review_reason)
        strip.presence = depth(evidence="insufficient_depth")
        update = Update()
        tracker.review_published_boxes(frame(2), update)
        self.assertEqual(strip.box_review_reason, STRIP_REASON)
        self.assertEqual(update.changed_tracks, {2})
        self.assertIs(body.box, old_box)
        np.testing.assert_array_equal(body.xyz, old_points)
        self.assertEqual(strip.state, "unknown")
        tracker._strip_review = ClearedStripReview()
        for t, event in enumerate(("nearer_surface", "out_of_view", "insufficient_depth"), 3):
            strip.presence = dict(evidence=event)
            tracker.review_published_boxes(frame(t), Update())
            self.assertEqual(strip.box_review_reason, STRIP_REASON)
        strip.presence = depth(evidence="surface_depth_agrees", same=248, farther=1)
        tracker.review_published_boxes(frame(6), Update())
        self.assertIsNone(strip.box_review_reason)

    def test_a_new_measured_view_restores_a_withheld_strip(self):
        body, strip = pair()
        strip.box_review_reason = STRIP_REASON
        strip.last_seen_ns = frame(4).stamp_ns
        strip.presence = {"evidence": "matched"}
        review = ClearedStripReview()
        self.assertFalse(review.review([body, strip], frame(4)))

    def test_no_vote_from_clipped_occluded_or_incomplete_projections(self):
        for evidence in (depth(valid=120, farther=116, same=3), depth(nearer=45, same=8),
                         depth(projected=70, valid=70, farther=66, same=1),
                         depth(evidence="nearer_surface"), depth(evidence="out_of_view")):
            body, strip = pair()
            review = ClearedStripReview()
            for step in (1, 2, 3):
                strip.presence = evidence.copy()
                self.assertFalse(review.review([body, strip], frame(step)))

    def test_no_vote_for_touching_edges_different_objects_or_motion(self):
        body, strip = pair()
        for a, b in (pair(.30), (body, replace(strip, motion_step=np.ones(3))),
                     (body, replace(strip, pending_move=object())), (body, replace(strip, hits=9)),
                     (body, replace(strip, articulation=SimpleNamespace(verified=True))),
                     (replace(body, last_motion_ns=1), strip),
                     (replace(body, semantic_feature=np.array([0., 1.])), strip),
                     (replace(body, surface=replace(body.surface, measured=np.zeros(len(body.xyz), bool))), strip)):
            review = ClearedStripReview()
            for step in (1, 2, 3):
                b.presence = depth()
                self.assertFalse(review.review([a, b], frame(step)))

    def test_do_not_count_repeats_or_combine_votes_across_geometry_changes(self):
        body, strip = pair()
        review = ClearedStripReview()
        for step in (1., 1., 1.03, 5.):
            strip.presence = depth()
            self.assertFalse(review.review([body, strip], frame(step)))
        strip.geometry_revision += 1
        strip.presence = depth()
        self.assertFalse(review.review([body, strip], frame(6)))
        strip.presence = depth()
        self.assertFalse(review.review([replace(body, global_id=9), strip], frame(7)))
