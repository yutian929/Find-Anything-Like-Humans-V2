"""Only explain an inactive duplicate with a unique, static measured owner."""

from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import FRAGMENT_REASON
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shared_surface import review_shared_surfaces
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, _Surface


def track(key, xyz, hits=16, label="case", color=100, start=1, end=9):
    box = Box((xyz.min(0) + xyz.max(0)) / 2, np.maximum(.01, np.ptp(xyz, axis=0)), 0.)
    surface = _Surface(xyz, np.full(xyz.shape, color, np.uint8), np.ones(len(xyz), bool))
    return Track(key, box, surface, int(start * 1e9), int(end * 1e9), None,
                 global_id=key, state="out_of_view", hits=hits, labels=Counter({label: hits}))


def check(*tracks, distinct=False, initial=None):
    blocked = {} if initial is None else initial.copy()
    review_shared_surfaces(list(tracks), 14_000_000_000, lambda a, b: distinct, blocked)
    return blocked


class SharedSurfaceTests(unittest.TestCase):
    def setUp(self):
        u, v = np.meshgrid(np.arange(-.30, .31, .02), np.arange(-.20, .21, .02))
        self.base = np.c_[u.ravel(), v.ravel(), np.zeros(u.size)]
        self.upright = self.base[:, [0, 2, 1]] + [0., .2, .20]
        self.whole = track(1, np.vstack((self.base, self.upright)))
        self.patch = self.base[(np.abs(self.base[:, 0]) < .18) & (np.abs(self.base[:, 1]) < .085)]
        self.detail = track(2, self.patch, hits=9, label="insert", start=3, end=8)

    def test_nested_surface_is_reversible_and_not_an_id_merge(self):
        previous = self.detail.xyz.copy()
        self.assertEqual(check(self.detail, self.whole), {2: FRAGMENT_REASON})
        np.testing.assert_array_equal(self.detail.xyz, previous)
        self.detail.box_review_reason = FRAGMENT_REASON
        self.assertFalse(check(self.whole, self.detail, distinct=True))
        self.assertFalse(check(self.whole, replace(self.detail, state="present")))
        self.assertEqual(check(self.whole, self.detail, initial={1: "occluded"}), {1: "occluded"})

    def test_neighbour_ambiguity_and_motion(self):
        other = replace(self.whole, global_id=3, local_track_id=3)
        self.assertFalse(check(other, self.detail, self.whole))
        for detail in (track(2, self.patch, color=220), track(2, self.patch + [0, 0, .055]),
                       replace(self.detail, state="moving"), replace(self.detail, pending_move=(None, 1)),
                       replace(self.detail, last_motion_ns=2), replace(self.detail, negative_hits=1),
                       replace(self.detail, surface=replace(self.detail.surface, measured=np.zeros(len(self.patch), bool)))):
            self.assertFalse(check(self.whole, detail))
        self.assertFalse(check(self.detail, replace(self.whole, support=object())))
        self.assertFalse(check(self.detail, replace(self.whole, state="absent")))

    def test_split_mask_with_an_interleaved_volume(self):
        xyz = np.vstack((self.base, self.upright))
        a = track(1, xyz, hits=3, end=4, label="first")
        b = track(2, xyz[::2] + [.003, 0., 0.], hits=3, start=4, end=5, label="second")
        self.assertEqual(check(a, b), {2: FRAGMENT_REASON})
        self.assertFalse(check(a, replace(b, first_seen_ns=a.last_seen_ns+1)))
        self.assertFalse(check(a, b, distinct=True))
        self.assertFalse(check(a, replace(b, state="present")))
        self.assertFalse(check(a, track(2, xyz[::2], color=220, hits=3, start=4, end=5)))

    def test_unsupported_island_stays_independent(self):
        xyz = self.patch + [0., 0., .25]
        large = track(1, np.vstack((self.base, xyz)))
        other = track(2, xyz, hits=6, start=3, end=8)
        self.assertFalse(check(large, other))

    def test_coincident_base_needs_surface_area_and_compatible_top(self):
        lower = self.base[(np.abs(self.base[:, 0]) < .13) & (self.base[:, 1] > .05)]
        top = self.upright[(np.abs(self.upright[:, 0]) < .13) & (self.upright[:, 2] > .11)]
        sub = track(2, np.vstack((lower, top - [0, .08, 0])), hits=12, start=4)
        self.assertEqual(check(self.whole, sub), {2: FRAGMENT_REASON})
        self.assertFalse(check(self.whole, sub, distinct=True))
        self.assertFalse(check(self.whole, track(2, np.vstack((lower, top + [0, .17, 0])))))
        self.assertFalse(check(self.whole, track(2, np.vstack((lower+[0, 0, .05], top - [0, .08, 0])))))

    def test_only_independent_cross_checked_offsets_explain_a_second_visit(self):
        y, z = np.meshgrid(np.linspace(-.05, .05, 9), np.linspace(0., .23, 13))
        p = np.c_[np.zeros(y.size), y.ravel(), z.ravel()]
        offset = np.array([.13, .02, 0.])
        a = track(1, p, end=8)
        b = track(2, p+offset, hits=4, start=8, end=10)
        c = track(3, p+[0., 1., 0.], label="tool", end=8)
        d = track(4, c.xyz+offset, label="tool", hits=4, start=6, end=10)
        self.assertFalse(check(a, b))
        self.assertEqual(check(d, b, a, c), {2: FRAGMENT_REASON, 4: FRAGMENT_REASON})
        self.assertFalse(check(a, b, c, d, distinct=True))
        self.assertFalse(check(a, b, c, replace(d, last_motion_ns=1)))
        self.assertFalse(check(a, b, c, replace(d, state="present")))
        self.assertFalse(check(a, b, c, track(4, c.xyz-offset, label="tool", hits=4, start=6, end=10)))
        self.assertFalse(check(a, b, c, replace(d, first_seen_ns=1_000_000_000)))
        self.assertFalse(check(a, b, c, d, replace(b, global_id=5, local_track_id=5)))

        # The same translations can relate two real rows of objects.
        # The new track was still a candidate on the frame they shared.
        from types import SimpleNamespace
        masks = set()
        one = SimpleNamespace(observation=None, cell_support=np.array([True, True, False, False]))
        two = SimpleNamespace(observation=None, cell_support=~one.cell_support)
        shared = [replace(a, last_view=one),
                  replace(b, last_view=two, last_seen_ns=a.last_seen_ns, global_id=None)]
        review_shared_surfaces(shared, a.last_seen_ns, lambda *_: False, {}, masks)
        self.assertEqual(masks, {(1, 2)})
        hidden = {}
        review_shared_surfaces([a, b, c, d], 14_000_000_000, lambda *_: False, hidden, masks)
        self.assertFalse(hidden)

    def test_parent_mask_including_a_solid_is_not_ownership(self):
        # A loose parent mask can include every point of a separate solid.
        for size in ((.15, .08, .19), (.49, .45, .14), (.56, .54, .41)):
            grid = np.meshgrid(*(np.linspace(0., s, 8) for s in size))
            obj = np.array(grid).reshape(3, -1).T
            parent = track(1, np.vstack((obj, self.whole.xyz, self.whole.xyz - [.3, 0., 0.])))
            other = track(2, obj, hits=7, label="separate", start=4, end=8)
            self.assertFalse(check(parent, other))
        self.assertFalse(check(self.whole, replace(self.detail, resume_pending=True)))

    def test_one_way_mask_containment_requires_joint_geometry_and_no_independent_sighting(self):
        from types import SimpleNamespace
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.shared_surface import NestedViews
        nested = NestedViews()
        body, part = self.whole, self.detail
        for t, size in ((body, 90), (part, 17)):
            t.semantic_feature = np.array([1., 0.])
            t.state = "present"
            t.last_view = SimpleNamespace(observation=None, surface=t.surface,
                                          cell_support=np.arange(100) < size)
        for i in range(5):
            part.last_seen_ns = body.last_seen_ns = (4 + i) * 10**9
            nested.observe([part, body], part.last_seen_ns)
            nested.observe([part, body], part.last_seen_ns)
            if i < 4:
                self.assertFalse(nested.explains(part, body))
        part.state = "out_of_view"
        for distinct, expect in ((True, {}), (False, {2: FRAGMENT_REASON})):
            withheld = {}
            review_shared_surfaces([part, body], 14_000_000_000, lambda *_: True,
                                   withheld, set(), nested, lambda *_: distinct)
            self.assertEqual(withheld, expect)
        displaced = track(2, self.patch + [0, 0, .1], hits=8)
        self.assertFalse(nested.explains(replace(part, surface=displaced.surface), body))
        self.assertFalse(nested.explains(replace(part, semantic_feature=np.array([0., 1.])), body))

    def test_detail_must_lie_in_the_plane(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.shared_surface import _flush_plane
        plane = track(1, self.base)
        self.assertTrue(_flush_plane(self.detail.surface, plane.surface))
        for other in (self.patch + [0., 0., .035], self.patch[:, [0, 2, 1]], self.patch[:10]):
            self.assertFalse(_flush_plane(track(2, other).surface, plane.surface))

    def test_early_patch_supported_by_a_later_whole_view(self):
        from types import SimpleNamespace
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.shared_surface import _wider_view
        body, part = self.whole, self.detail
        body.first_seen_ns = 4 * 10**9
        part.hits = 4
        part.semantic_feature = body.semantic_feature = np.array([1., 0.])
        part.last_view = SimpleNamespace(surface=body.surface, observation=SimpleNamespace(box=body.box))
        self.assertTrue(_wider_view(part, body, (1., 1., 0., 0.)))
        part.last_view.surface = track(3, body.xyz + [0., 0., .5]).surface
        self.assertFalse(_wider_view(part, body, (1., 1., 0., 0.)))
