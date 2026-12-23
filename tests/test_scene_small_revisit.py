"""An independently measured neighbour can validate a small return-pass copy."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import FRAGMENT_REASON
from falhv2.map_maintainer.object_map.instance_mapping.mapping.small_revisit import review_small_revisits
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import Track, _Surface, _View


NOW = 20_000_000_000


def scene():
    rng = np.random.default_rng(15)
    body = rng.uniform([-.05, -.02, .85], [.05, .02, .88], (30, 3))
    neighbour = rng.uniform([-.03, .09, .86], [.03, .16, .96], (40, 3))
    tracks = {}
    for i, points in enumerate((body, body, neighbour, neighbour), 1):
        old = i % 2 == 1
        xyz = points + np.array([.06, .02, 0.]) * old
        surface = _Surface(xyz, np.full(xyz.shape, 120, dtype=np.uint8), np.ones(len(xyz), bool))
        feature = np.array([1., 0.]) if i <= 2 else np.array([0., 1.])
        view = _View(SimpleNamespace(box=_fit_box(surface, 0., False)), surface, np.ones(2, bool),
                     feature, np.array([.08 * old, -1.6, 1.5]))
        if i == 1:
            surface = replace(surface, xyz=surface.xyz + [0., .14, 0.])
        box = _fit_box(surface, 0., False)
        tracks[i] = Track(i, box, surface, 1, NOW - (3 if old else 1) * 10**9, view,
                          global_id=i, hits=7, state='out_of_view', anchor=box,
                          semantic_feature=feature, features=[feature, feature],
                          reference_views=[(23, -1, 2, 1, .3), (5, -1, 4, 1, .4)])
    return tracks


def review(tracks, separate=lambda *_: False, masks=None):
    withheld = {}
    review_small_revisits(tracks.values(), NOW, separate, withheld, masks)
    return withheld


class SmallRevisitTests(TestCase):
    def test_only_stale_copy_is_withheld_and_new_evidence_releases_it(self):
        tracks = scene()
        self.assertEqual(review(tracks), {1: FRAGMENT_REASON})
        tracks[1].box_review_reason = FRAGMENT_REASON
        self.assertEqual(review(tracks), {1: FRAGMENT_REASON})
        self.assertEqual(len(tracks), 4)
        tracks[1].surface = tracks[1].last_view.surface
        self.assertEqual(review(tracks), {})

    def test_neighbour_angles_and_distinct_masks_are_mandatory(self):
        self.assertEqual(review(scene(), lambda *_: True), {})
        self.assertEqual(review(scene(), masks={(1, 2)}), {})
        for key, change in ((3, dict(state='absent')), (4, dict(last_seen_ns=NOW)),
                            (1, dict(last_motion_ns=1)), (2, dict(negative_hits=2)),
                            (1, dict(reference_views=[(0, -1, 2, 1, .3)])),
                            (2, dict(semantic_feature=np.array([0., 1.])))):
            with self.subTest(key=key, change=change):
                tracks = scene()
                tracks[key] = replace(tracks[key], **change)
                self.assertEqual(review(tracks), {})
        tracks = scene()
        tracks[5] = replace(tracks[3], global_id=5, local_track_id=5)
        self.assertEqual(review(tracks), {})
        tracks = scene()
        witness = tracks[3].last_view
        witness.surface = replace(witness.surface, xyz=witness.surface.xyz + [.1, 0., 0.])
        self.assertEqual(review(tracks), {})


class SmallRevisitHistoryTests(TestCase):
    def setUp(self):
        self.sample = scene()
        self.history = {}
        self.tracks = {key: self.sample[key] for key in (1, 3)}

    def check(self, stamp=NOW, **kwargs):
        withheld = {}
        review_small_revisits(self.tracks.values(), stamp, lambda *_: False, withheld,
                              history=self.history, **kwargs)
        return withheld

    def revisit(self, *, other=False):
        self.check(self.sample[1].last_seen_ns)
        self.tracks[2] = self.sample[2]
        # The same reference has advanced to the second frame. Its first
        # measurement is no longer available from the last_view field.
        self.tracks[3] = replace(self.sample[4], global_id=3, local_track_id=3)
        if other:
            self.tracks[3].last_seen_ns = NOW
            self.tracks[4] = self.sample[4]
        self.check(self.sample[2].last_seen_ns)

    def test_same_landmark_remains_measurable_across_both_frames(self):
        self.revisit()
        self.assertFalse(review(self.tracks))
        self.assertEqual(self.check(), {1: FRAGMENT_REASON})
        self.assertFalse(self.check(distinct_masks={(1, 2)}))
        self.tracks[3].last_seen_ns = NOW
        self.assertEqual(self.check(), {1: FRAGMENT_REASON})
        self.tracks[3].last_motion_ns = NOW
        self.assertFalse(self.check())
        self.tracks[3].last_motion_ns = None
        self.assertFalse(self.check())

    def test_different_landmarks_cannot_recover_missing_observation(self):
        self.revisit(other=True)
        self.assertFalse(self.check())

    def test_ambiguous_neighbour_does_not_become_unique_on_departure(self):
        self.tracks[5] = replace(self.tracks[3], global_id=5, local_track_id=5)
        self.revisit()
        self.assertFalse(self.check())
        del self.tracks[5]
        self.assertFalse(self.check())

    def test_new_view_invalidates_old_pair_and_bounds_cache(self):
        self.revisit()
        self.assertEqual(self.check(), {1: FRAGMENT_REASON})
        self.tracks[1].last_seen_ns = NOW
        self.assertFalse(self.check())
        self.assertNotIn((1, NOW - 3 * 10**9), self.history)
        self.tracks.clear()
        self.check()
        self.assertFalse(self.history)

    def test_unrelated_track_at_old_position_does_not_replace_saved_landmark(self):
        self.revisit()
        self.tracks[5] = replace(self.sample[3], global_id=5, local_track_id=5)
        self.assertFalse(self.check())
