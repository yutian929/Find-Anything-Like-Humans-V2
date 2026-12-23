"""Disambiguate occluded and distant views from separate physical objects."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import (
    FRAGMENT_REASON, publication_checks,
)
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import (
    restore_track, track_arrays, track_record,
)
import test_scene_duplicates as fixtures


def cloud(size, center, count=1200):
    rng = np.random.default_rng(135)
    return (rng.random((count, 3)) - .5) * size + center


def track(key, points, label, count, color, first, last, similarity=1., distance=2.):
    t = fixtures.RepeatedSurfaceTests.body(key, points, label, count, color)
    t.first_seen_ns, t.last_seen_ns = first * 10**9, last * 10**9
    t.last_view.observer = t.box.center - [0., distance, 0.]
    t.semantic_feature = np.array([similarity, np.sqrt(1. - similarity**2)])
    t.feature_sum = t.semantic_feature.copy()
    t.features = [t.semantic_feature]
    return t


class ObscuredTests(unittest.TestCase):
    def check(self, expected, *tracks):
        for group in (tracks, reversed(tracks)):
            self.assertEqual(publication_checks(group, 14_000_000_000), expected)

    def setUp(self):
        self.strip = cloud([.12, .12, .36], [0., 0., .9], 110)
        self.large = cloud([.75, .3, .36], [0., 0., .9])
        self.full = track(1, np.vstack([self.strip, self.large]), "instrument", 14, 115, 1, 6)
        self.piece = track(2, self.strip, "instrument", 3, 40, 8, 10, .895)

    def test_shadowed_strip_after_full_view_rechecks_on_reload_and_reappearance(self):
        expected = {2: FRAGMENT_REASON}
        self.check(expected, self.full, self.piece)
        self.piece.box_review_reason = FRAGMENT_REASON
        restored = [restore_track(t.local_track_id, t.global_id, track_record(t), track_arrays(t))
                    for t in (self.full, self.piece)]
        self.check(expected, *restored)
        self.check({}, self.full, replace(self.piece, state="present"))
        self.check({}, self.full, replace(self.piece, last_seen_ns=13_500_000_000))
        self.check({}, self.full, replace(self.piece, surface=replace(
            self.piece.surface, xyz=self.strip + [0., .45, 0.])))

    def test_same_frame_shared_parent_motion_unmeasured_and_color_veto(self):
        for changes in (dict(first_seen_ns=self.full.first_seen_ns), dict(last_seen_ns=self.full.last_seen_ns),
                        dict(last_motion_ns=8_000_000_000), dict(pending_move=(self.piece.last_view, 1)),
                        dict(surface=replace(self.piece.surface, measured=np.arange(110) < 82)),
                        dict(surface=replace(self.piece.surface, colors=np.tile([210, 20, 10], (110, 1)))),
                        dict(semantic_feature=np.array([0., 1.]))):
            with self.subTest(change=list(changes)):
                self.check({}, self.full, replace(self.piece, **changes))
        visible = replace(self.full, state="present", last_seen_ns=14_000_000_000)
        self.check({}, self.piece, visible, replace(visible, global_id=3, local_track_id=3))

    def test_separate_item_in_a_broad_mask_cannot_be_removed_by_label(self):
        side = self.strip + [.55, 0., 0.]
        broad = track(1, np.vstack([side, self.large]), "instrument", 20, 115, 1, 6)
        self.check({}, broad, track(2, side, "instrument", 3, 40, 8, 10, .895))
        self.check({}, self.full, replace(self.piece, labels=Counter(accessory=3)))

    def test_different_name_needs_shared_history_and_a_recent_matching_view(self):
        self.full.labels["arm"] = 1
        other = track(2, self.strip, "arm", 3, 40, 8, 10, .935)
        self.check({2: FRAGMENT_REASON}, self.full, other)
        self.check({}, replace(self.full, labels=Counter(instrument=14)), other)
        view = replace(other.last_view, surface=replace(other.surface, xyz=self.strip + [0., .55, 0.]))
        self.check({}, self.full, replace(other, last_view=view))

    def test_upper_section_needs_reverse_support_across_the_top(self):
        top = cloud([.75, .26, .55], [0., 0., 1.3], 440)
        base = cloud([.8, .35, .95], [0., 0., .55], 1500)
        parent = track(1, np.vstack([base, top]), "frame", 26, 115, 1, 12)
        parent.labels["rack"] = 2
        other = track(2, top, "rack", 15, 40, 5, 9, .92)
        other.labels["frame"] = 1
        self.check({2: FRAGMENT_REASON}, parent, other)
        self.check({}, parent, replace(other, labels=Counter(rack=15)))
        remote = cloud([.6, .1, .2], [0., .24, 1.45], 1000)
        side = replace(parent, surface=track(3, np.vstack([base, top, remote]), "frame", 25,
                                              115, 1, 12).surface)
        self.check({}, side, other)

    def test_distant_spread_requires_bounding_observations_and_matched_height(self):
        near = cloud([.5, .35, .8], [0., 0., .55], 1400)
        far = np.vstack([near, cloud([.85, .6, .8], [0., 0., .55], 1200)])
        body = track(1, near, "fabric", 18, 45, 1, 12)
        body.labels["chair"] = 3
        old = track(2, far, "chair", 12, 110, 3, 10, .85, 4.)
        self.check({2: FRAGMENT_REASON}, body, old)
        self.check({}, body, replace(old, last_view=body.last_view))
        self.check({}, body, replace(old, box=replace(old.box, size=old.box.size + [0., 0., .25])))
        self.check({}, replace(body, last_seen_ns=8_000_000_000), old)

    def test_upright_with_unstable_heading_requires_agreement_at_each_height(self):
        base = cloud([.60, .36, .20], [0., 0., .17], 400)
        pole = cloud([.075, .075, .6], [0., 0., .82], 180)
        top = cloud([.60, .18, .20], [0., 0., 1.46], 400)
        points = np.vstack([base, pole, top])
        body = track(1, points, "stand", 20, 45, 1, 12)
        other = track(2, points[::2], "stand", 7, 95, 5, 9, .96)
        other.box = replace(other.box, yaw=.47)
        self.check({2: FRAGMENT_REASON}, body, other)
        # Identical end sections cannot explain two separate middle supports.
        shifted = np.vstack([base, pole + [.22, 0., 0.], top])[::2]
        self.check({}, body, replace(other, surface=replace(other.surface, xyz=shifted)))
        self.check({}, body, replace(other, labels=Counter(holder=7)))
        self.check({}, body, replace(other, last_seen_ns=body.last_seen_ns))
        self.check({}, body, replace(other, hits=15))
        self.assertFalse(publication_checks([body, other], 14_000_000_000,
                                            separate=lambda first, second: True))

    def test_interrupted_identity_requires_repeated_names_and_fresh_surface_support(self):
        points = cloud([.46, .32, .74], [.5, .2, .65])
        original = track(1, points, "bag", 8, 80, 1, 12)
        original.labels = Counter(bag=5, case=3)
        other = track(2, points + .003, "box", 10, 95, 4, 9, .935)
        other.labels = Counter(box=7, case=3)
        self.check({2: FRAGMENT_REASON}, original, other)
        self.check({}, original, replace(other, labels=Counter(box=9, case=1)))
        self.check({}, replace(original, labels=Counter(bag=7, box=1)), other)
        self.check({}, replace(original, last_seen_ns=8_000_000_000), other)
        self.assertFalse(publication_checks([original, other], 14_000_000_000,
                                            separate=lambda first, second: True))
        for t in (original, other):
            shifted = replace(t.last_view.surface, xyz=t.xyz + [0., .4, .0])
            changed = replace(t, last_view=replace(t.last_view, surface=shifted))
            self.check({}, changed, other if t is original else original)

    def test_short_identity_recovers_full_height_strip_with_independent_support(self):
        original = replace(self.full, hits=10)
        self.check({2: FRAGMENT_REASON}, original, self.piece)
        view = replace(self.piece.last_view, surface=replace(
            self.piece.surface, xyz=self.strip + [0., .55, 0.]))
        self.check({}, original, replace(self.piece, last_view=view))

    def test_long_range_halo_around_a_shorter_revisited_track(self):
        near = cloud([.45, .28, .68], [0., 0., .61], 1400)
        far = np.vstack([near, cloud([.91, .60, .85], [0., 0., .525], 1300)])
        current = track(1, near, "bag", 8, 40, 1, 12)
        old = track(2, far, "bag", 13, 115, 3, 10, .86, 4.)
        self.check({2: FRAGMENT_REASON}, current, old)
        view = replace(current.last_view, surface=replace(
            current.surface, xyz=current.xyz + [0., 1., 0.]))
        self.check({}, replace(current, last_view=view), old)
        self.check({}, current, replace(old, last_view=current.last_view))
