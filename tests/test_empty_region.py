"""Only withhold stale geometry after independent, unobstructed depth evidence."""

from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.empty_region import (
    EMPTY_REASON, review_empty_regions,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import DepthReference
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, _Surface


class EmptyRegionTests(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(-.15, .15, 10), np.linspace(-.09, .09, 7))
        xyz = np.c_[x.ravel(), y.ravel(), np.full(x.size, 1.8)]
        surface = _Surface(xyz, np.full(xyz.shape, 127, np.uint8), np.ones(x.size, bool))
        box = Box(np.array([0., 0., 1.8]), np.array([.3, .18, .02]), 0.)
        self.track = Track(1, box, surface, 1, 2, None, global_id=1, state="unknown", hits=5)
        k = np.array([[120., 0., 160.], [0., 120., 120.], [0., 0., 1.]])
        self.a = DepthReference(np.full((240, 320), 3.), k, np.eye(4), 1_000_000_000)
        pose = np.eye(4)
        pose[0, 3] = .12
        self.b = DepthReference(self.a.raw_depth.copy(), k, pose, 1_400_000_000)

    def check(self, **fields):
        withheld = {}
        review_empty_regions([replace(self.track, **fields)], self.b, self.a, withheld)
        return withheld

    def test_two_distinct_views_clear_and_a_new_measurement_restores(self):
        self.assertEqual(self.check(), {1: EMPTY_REASON})
        self.assertFalse(self.check(last_seen_ns=self.a.stamp_ns))
        self.assertFalse(self.check(state="present"))
        self.assertFalse(self.check(state="occluded"))
        self.assertFalse(self.check(state="moving"))
        self.assertFalse(self.check(box=replace(self.track.box, partial=True)))
        self.assertFalse(self.check(support=object()))
        self.assertFalse(self.check(box_review_reason="other"))
        self.a = None
        self.assertFalse(self.check())
        self.assertEqual(self.check(box_review_reason=EMPTY_REASON, state="out_of_view"), {1: EMPTY_REASON})
        self.assertFalse(self.check(box_review_reason=EMPTY_REASON, last_seen_ns=self.b.stamp_ns))
        self.assertFalse(self.check(box_review_reason=EMPTY_REASON, presence={"evidence": "surface_depth_agrees"}))

    def test_occluders_people_and_holes_veto_clearance(self):
        self.b.raw_depth[120, 152] = 2.
        self.assertFalse(self.check())
        self.b.raw_depth[120, 152] = 3.
        mask = np.zeros_like(self.a.raw_depth, dtype=bool)
        mask[120, 160] = True
        self.a = replace(self.a, person_mask=mask)
        self.assertFalse(self.check())
        mask.fill(False)
        self.a.raw_depth[112:126, 145:170] = 0.
        self.assertFalse(self.check())

    def test_stale_nearly_identical_or_cropped_frames_give_no_vote(self):
        self.assertFalse(self.check(surface=replace(self.track.surface,
                                                   measured=np.arange(len(self.track.xyz)) < 3)))
        self.a = replace(self.a, stamp_ns=self.b.stamp_ns - 50_000_000)
        self.assertFalse(self.check())
        self.a = replace(self.a, stamp_ns=1_000_000_000, T_map_camera=self.b.T_map_camera.copy())
        self.assertFalse(self.check())
        self.a.T_map_camera[0, 3] = 2.38
        self.assertFalse(self.check())

    def test_sparse_surface_uses_the_backed_ray_count(self):
        xyz = self.track.xyz[::20]
        sparse = _Surface(xyz, self.track.colors[::20], np.ones(len(xyz), bool))
        self.assertEqual(self.check(surface=sparse), {1: EMPTY_REASON})
        self.assertFalse(self.check(surface=sparse, box_review_reason=EMPTY_REASON, presence={"same": 4}))
        self.assertTrue(self.check(surface=sparse, box_review_reason=EMPTY_REASON, presence={"same": 2}))

    def test_publication_releases_track_without_deleting_geometry(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import (
            MapTracker, TrackerConfig, Update,
        )
        tracker = MapTracker(TrackerConfig(refresh_surfaces=True, fast_clearance=True))
        tracker.tracks[1] = self.track
        tracker._depth_history.extend((self.a, self.b))
        result = Update()
        tracker.review_published_boxes(self.b, result)
        self.assertEqual(self.track.box_review_reason, EMPTY_REASON)
        self.assertEqual(result.changed_tracks, {1})
        self.assertIs(tracker.tracks[1], self.track)
        self.track.presence = {"evidence": "surface_depth_agrees"}
        tracker.review_published_boxes(replace(self.b, stamp_ns=self.b.stamp_ns+1), result)
        self.assertIsNone(self.track.box_review_reason)
        self.assertEqual(result.events[-1]["evidence"], "geometry_reconfirmed")

    def test_departure_requires_unique_arrival_and_two_cleared_regions(self):
        from types import SimpleNamespace
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.empty_region import (
            DEPARTED_REASON, review_departures,
        )
        host = replace(self.track, semantic_feature=np.array([1., 0.]))
        detail = replace(host, global_id=2, local_track_id=2)
        candidate = replace(host, global_id=3, local_track_id=3, state="present",
                            first_seen_ns=10, last_seen_ns=self.b.stamp_ns,
                            box=replace(host.box, center=host.box.center + [1., 0., 0.]))
        frame = SimpleNamespace(**vars(self.b), rgb=np.full((240, 320, 3), 127, np.uint8))
        pairs = SimpleNamespace(votes={(2, 1): (10, 2)}, explains=lambda *_: True)

        def evaluate(*tracks):
            hidden = {}
            review_departures(tracks, frame, self.a, pairs, hidden)
            return hidden

        self.assertFalse(evaluate(host, detail))
        self.assertFalse(evaluate(host, detail, candidate, replace(candidate, global_id=4, local_track_id=4)))
        self.assertEqual(evaluate(host, detail, candidate), {1: DEPARTED_REASON, 2: DEPARTED_REASON})
        self.assertFalse(evaluate(host, replace(detail, state="occluded"), candidate))
        self.a.raw_depth.fill(1.8)
        self.assertFalse(evaluate(host, detail, candidate))
        host.box_review_reason = DEPARTED_REASON
        self.assertEqual(evaluate(host), {1: DEPARTED_REASON})
        frame.raw_depth.fill(1.8)
        self.assertFalse(evaluate(host))
