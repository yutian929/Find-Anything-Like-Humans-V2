"""Review sparse, repeated small objects without losing neighbours or parts."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import (
    FRAGMENT_REASON, publication_checks,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import (
    restore_track, track_arrays, track_record,
)
import test_scene_duplicates as duplicates


def small(key, *, label="fitting", shift=(0., 0., 0.), color=110, yaw=0., dense=False):
    points = np.indices((4, 4, 2) if dense else (4, 2, 2)).reshape(3, -1).T
    xyz = (points / points.max(0) - .5) * [.085, .060, .045] + shift
    track = duplicates.RepeatedSurfaceTests.body(key, xyz + [1., 1., .8], label, 30 if dense else 4, color)
    rotation = axes(yaw)
    track.box = replace(track.box, center=track.box.center @ rotation.T, yaw=yaw)
    track.surface = replace(track.surface, xyz=track.xyz @ rotation.T)
    track.first_seen_ns = 1 if dense else 2_000_000_000
    track.last_seen_ns = 6_000_000_000 if dense else 4_000_000_000
    return track


class SmallOverlapTests(unittest.TestCase):
    stamp = 8_000_000_000

    def setUp(self):
        self.body = small(1, dense=True)
        self.copy = small(2, shift=(.035, .006, .0))

    def check(self, expected, *tracks):
        for group in (tracks, reversed(tracks)):
            self.assertEqual(publication_checks(group, self.stamp), expected)

    def test_sparse_repeat_is_reversible_and_survives_checkpoint(self):
        expected = {2: FRAGMENT_REASON}
        self.check(expected, self.body, self.copy)
        self.copy.box_review_reason = FRAGMENT_REASON
        pair = [restore_track(t.local_track_id, t.global_id, track_record(t), track_arrays(t))
                for t in (self.body, self.copy)]
        self.check(expected, *pair)
        self.check({}, self.body, replace(self.copy, state="present"))
        self.check({}, self.body, replace(self.copy, last_seen_ns=7_500_000_000))
        self.check({}, self.body, replace(self.copy, hits=10))
        self.check({}, self.body, replace(self.copy, surface=small(2, shift=(.12, 0., 0.)).surface))
        self.assertEqual(publication_checks(pair, self.stamp, check_panels=False), {})

    def test_alternating_names_need_repeated_evidence_both_ways(self):
        other = small(2, label="switch", shift=(.02, .01, .0))
        other.semantic_feature = np.array([.94, np.sqrt(1 - .94**2)])
        self.body.labels = Counter(fitting=22, switch=8)
        self.check({}, self.body, other)
        other.labels = Counter(switch=2, fitting=2)
        self.check({2: FRAGMENT_REASON}, self.body, other)
        self.body.labels = Counter(fitting=29, switch=1)
        self.check({}, self.body, other)

    def test_independent_observation_ambiguity_motion_and_measurement(self):
        self.check({}, self.body, self.copy, replace(self.body, global_id=3, local_track_id=3))
        for edit in (dict(last_seen_ns=self.body.last_seen_ns), dict(first_seen_ns=self.body.first_seen_ns),
                     dict(last_motion_ns=self.copy.last_seen_ns), dict(pending_move=(self.copy.last_view, 1)),
                     dict(semantic_feature=np.array([0., 1.])), dict(box=replace(self.copy.box, partial=True)),
                     dict(surface=replace(self.copy.surface, measured=np.arange(16) < 12))):
            with self.subTest(change=list(edit)):
                self.check({}, self.body, replace(self.copy, **edit))
        self.check({}, self.body, small(2, color=210))

    def test_adjacent_or_stacked_equal_objects_remain_distinct(self):
        for yaw in (-.87, 0., .65):
            body = small(1, dense=True, yaw=yaw)
            for shift in ((0., .061, 0.), (0., 0., .046), (.086, 0., 0.)):
                for dense in (True, False):
                    with self.subTest(yaw=yaw, shift=shift, dense=dense):
                        other = small(2, shift=shift, yaw=yaw, dense=dense)
                        self.check({}, body, replace(other, first_seen_ns=2_000_000_000,
                                                     last_seen_ns=4_000_000_000))

    def test_a_tiny_item_in_a_coarse_mask_is_not_its_parent(self):
        rng = np.random.default_rng(80)
        cloud = np.vstack([self.copy.xyz, rng.uniform([.6, .6, .45], [1.4, 1.4, .9], (600, 3))])
        large = duplicates.RepeatedSurfaceTests.body(1, cloud, label="container", hits=38)
        large.last_seen_ns = 6_000_000_000
        self.check({}, large, self.copy)
