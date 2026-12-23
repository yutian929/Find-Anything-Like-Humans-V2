"""Whole-body fusion under sparse observations and checkpoint recovery."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _projections, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig, Update
from falhv2.map_maintainer.object_map.instance_mapping.storage.map_store import MapProgress, MapStore
from test_scene_duplicates import panel


def observation(index, distance=2., feature=(1., 0.), width=.36):
    frame = panel(index, distance=distance, width=width)
    item = replace(frame.observations[0], feature=np.array(feature))
    return replace(frame, observations=[item])


class RevisitedBodyTests(unittest.TestCase):
    def setUp(self):
        self.tracker = MapTracker(TrackerConfig(refresh_surfaces=True, complement_views=True,
                                                confirm_deadline_s=.75, removal_evidence_window_s=6.5))
        for i in range(4):
            self.tracker.update(observation(i))
        self.old = self.tracker.tracks[1]

    def test_candidate_held_by_consolidator_reuses_old_id_after_two_sparse_views(self):
        # No original camera snapshot remains after loading a checkpoint.
        self.tracker._consolidation._recent.clear()
        def fresh_association(*args):
            current = self.tracker.tracks.get(2)
            return ({} if current is None else {0: current}), set()

        with patch.object(self.tracker._matcher, "match", side_effect=fresh_association):
            one = self.tracker.update(observation(20, 1.994))
            self.assertEqual(one.assignments, {1: "C2"})
            two = self.tracker.update(observation(28, 1.994))
        self.assertEqual(two.assignments, {1: "G1"})
        self.assertEqual(list(self.tracker.tracks), [1])
        self.assertFalse(self.tracker.aliases)
        self.assertEqual(self.old.hits, 6)
        self.assertEqual(self.old.state, "present")
        self.assertAlmostEqual(np.ptp(self.old.xyz[:, 0]), .006, places=5)

    def new_copy(self, **kw):
        frame = observation(12, **kw)
        view = _views(frame, self.tracker.config)[0]
        copy = self.tracker._new_track(view, frame.stamp_ns, Update())
        copy.hits = 3
        self.tracker._confirm(copy, frame.stamp_ns, Update())
        self.old.state = "unknown"
        return copy

    def revisit(self, current, index, *, bad_depth=False, **kw):
        frame = observation(index, **kw)
        if bad_depth:
            frame.raw_depth[:] = 0.
        current.last_seen_ns = frame.stamp_ns
        update = Update(assignments={1: current.key})
        self.tracker._join_revisits(frame, _projections(self.tracker.tracks.values(), frame), update)
        return update

    def test_confirmed_copy_transfers_geometry_features_aliases_and_checkpoint(self):
        copy = self.new_copy(distance=1.994, feature=(.999, .03))
        self.tracker.aliases["G7"] = copy.key
        before = self.old.feature_sum.copy() + copy.feature_sum
        with TemporaryDirectory() as directory:
            path = Path(directory)/"instances.db"
            with MapStore(path, .5, None) as store:
                store.save(self.tracker, MapProgress(12, 12, copy.last_seen_ns), final=True)
                self.revisit(copy, 20, distance=1.994)
                self.assertIn(2, self.tracker.tracks)
                update = self.revisit(copy, 28, distance=1.994)
                self.assertEqual(update.assignments, {1: "G1"})
                self.assertEqual(update.changed_tracks, {1, 2})
                store.save(self.tracker, MapProgress(28, 28, copy.last_seen_ns), changed_tracks=update.changed_tracks,
                           final=True)
            resumed = MapTracker(self.tracker.config)
            with MapStore(path, .5, None, resume=True) as store:
                store.restore(resumed)
            self.assertEqual(resumed.aliases, {"G2": "G1", "G7": "G1"})
            self.assertEqual(list(resumed.tracks), [1])
            saved = resumed.tracks[1]
            self.assertEqual(saved.last_seen_ns, copy.last_seen_ns)
            self.assertEqual(saved.hits, 7)
            np.testing.assert_allclose(saved.feature_sum, before)
            np.testing.assert_array_equal(saved.xyz, self.old.xyz)
            self.assertAlmostEqual(np.ptp(saved.xyz[:, 0]), .006, places=5)

    def test_motion_interleaving_independence_and_missing_depth_veto_retirement(self):
        copy = self.new_copy()
        for veto in ("motion", "same_time", "independent", "no_depth"):
            with self.subTest(veto=veto):
                self.old.last_motion_ns = self.old.last_seen_ns if veto == "motion" else None
                copy.first_seen_ns = self.old.last_seen_ns if veto == "same_time" else self.old.last_seen_ns + 1
                self.tracker._consolidation._separate = {(1, 2): 3} if veto == "independent" else {}
                for index in (20, 28):
                    self.revisit(copy, index, bad_depth=veto == "no_depth")
                self.assertEqual(len(self.tracker.tracks), 2)

    def test_parallel_neighbour_distinct_appearance_and_component_are_not_fused(self):
        for kw in (dict(distance=1.967), dict(feature=(0., 1.)), dict(width=.14)):
            with self.subTest(**kw):
                copy = self.new_copy(**kw)
                for index in (20, 28):
                    self.revisit(copy, index, **kw)
                self.assertIn(copy.local_track_id, self.tracker.tracks)
                del self.tracker.tracks[copy.local_track_id]

    def test_tiny_patch_requires_independent_alignment_and_two_depth_votes(self):
        from test_instance_tracking import capture, observation as patch_observation

        for aligned, delta, merged in ((True, .003, True), (False, .003, False), (True, .052, False)):
            with self.subTest(aligned=aligned, delta=delta):
                tracker = MapTracker(self.tracker.config)
                for i in range(4):
                    tracker.update(capture(i, [patch_observation(1, 0., width=.06, feature=(1., 0.))], 2.))
                item = patch_observation(1, delta, width=.06, feature=(1., 0.))
                frame = capture(12, [item], 2.)
                view = _views(frame, tracker.config)[0]
                copy = tracker._new_track(view, frame.stamp_ns, Update())
                copy.hits = 3
                tracker._confirm(copy, frame.stamp_ns, Update())
                tracker.tracks[1].state = "unknown"
                self.assertLess(copy.surface.measured_count, 20)
                for i in (22, 32):
                    frame = replace(capture(i, [item], 2.), context_transform=np.eye(4) if aligned else None)
                    copy.last_seen_ns = frame.stamp_ns
                    tracker._join_revisits(frame, _projections(tracker.tracks.values(), frame),
                                           Update(assignments={1: copy.key}))
                    if i == 22:
                        self.assertIn(2, tracker.tracks)
                self.assertEqual(2 not in tracker.tracks, merged)


class PublishedComponentTests(unittest.TestCase):
    def setUp(self):
        from test_scene_duplicates import RepeatedSurfaceTests
        body = RepeatedSurfaceTests.body
        x, y = np.meshgrid(np.linspace(-.08, .08, 10), np.linspace(-.04, .04, 6))
        flat = np.c_[x.ravel(), y.ravel(), np.full(x.size, .8)]
        # The weaker mask includes some points up the side of the housing.
        side = flat[:16] + [.08, -.04, .12]
        extended = np.vstack((flat, side))
        x, y = np.meshgrid(np.linspace(-.32, .32, 26), np.linspace(-.22, .22, 18))
        surface = np.vstack((np.c_[x.ravel(), y.ravel(), np.full(x.size, .8)], extended))
        self.body = body(1, surface, label="machine", hits=60)
        self.detail = body(2, flat, label="keypad", hits=30)
        self.copy = body(3, extended, label="keypad", hits=15)
        self.copy.last_seen_ns -= 1_200_000_000

    def test_component_copy_requires_a_unique_broader_body(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
        tracks = [self.copy, self.detail, self.body]
        self.assertEqual(publication_checks(tracks, 6_000_000_000), {3: "reobserved_fragment"})
        self.assertFalse(publication_checks(tracks[:2], 6_000_000_000))
        other = replace(self.body, local_track_id=4, global_id=4, state="present")
        self.body.state = "present"
        self.assertFalse(publication_checks(tracks + [other], 6_000_000_000))
        self.copy.state = "present"
        self.assertFalse(publication_checks(tracks, 6_000_000_000))

    def test_distinct_components_remain_independent(self):
        from collections import Counter
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
        for change in (dict(labels=Counter(mouse=15)), dict(last_seen_ns=self.detail.last_seen_ns),
                       dict(semantic_feature=np.array([0., 1.])), dict(last_motion_ns=self.copy.last_seen_ns)):
            tracks = [self.body, self.detail, replace(self.copy, **change)]
            self.assertFalse(publication_checks(tracks, 6_000_000_000))

    def test_brief_component_still_requires_measured_body_and_unique_peer(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
        from test_scene_duplicates import RepeatedSurfaceTests

        # A short view includes part of the upper housing as well as the keypad.
        brief = replace(self.copy, hits=2)
        check = lambda items: publication_checks(items, 6_000_000_000)
        self.assertEqual(check([self.body, self.detail, brief]), {3: "reobserved_fragment"})
        self.assertFalse(check([self.detail, brief]))
        self.assertFalse(check([self.body, self.detail, replace(brief, state="present")]))
        other = RepeatedSurfaceTests.body(4, self.detail.xyz + [.20, 0., 0.], label="keypad", hits=2)
        other.last_seen_ns = brief.last_seen_ns
        self.assertFalse(check([self.body, self.detail, other]))
        self.assertFalse(check([self.body, self.detail, replace(brief, semantic_feature=np.array([.90, .436]))]))
