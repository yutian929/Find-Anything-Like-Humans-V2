"""A compact surface may contract only with independent depth evidence."""

from dataclasses import replace
import unittest

import numpy as np

from test_instance_tracking import capture, observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.extent_review import compact_refit, review_shared_ends
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, TrackerConfig, Update, _Surface


def cloud(points):
    return _Surface(points, np.zeros_like(points, np.uint8), np.ones(len(points), bool))


def track_with(frame, base, extra):
    surface = cloud(np.vstack((base, extra)))
    box = _fit_box(surface, 0., False)
    view = _views(frame, TrackerConfig())[0]
    return Track(1, box, surface, 1, frame.stamp_ns, view, global_id=2,
                 state="present", hits=6, anchor=box)


class ExtentReview(unittest.TestCase):
    def setUp(self):
        self.frame = capture(2, [observation(1, 0., width=.16)], 2.)
        self.base = self.frame.observations[0].xyz
        self.tail = np.column_stack((np.linspace(.36, .45, 18), np.zeros(18), np.full(18, 2.)))
        self.frame.raw_depth[:, 120:] = 3.

    def test_revisit_without_a_new_mask_can_verify_clearance(self):
        track = track_with(self.frame, self.base, self.tail)
        track.last_seen_ns -= 1
        track.state = "unknown"
        tracker = MapTracker(TrackerConfig(refresh_surfaces=True, consolidate_instances=False))
        tracker.tracks[1] = track
        result = Update()
        tracker.review_published_boxes(replace(self.frame, observations=[]), result)
        self.assertEqual(result.changed_tracks, {1})
        np.testing.assert_array_equal(track.xyz, self.base)
        self.assertIs(track.anchor, track.box)
        self.assertLess(track.box.size.max(), .18)
        self.assertEqual(track.geometry_revision, track.box_fitted_revision)
        self.assertFalse(compact_refit(track, self.frame, .025))

    def test_keep_occluded_or_supported_ends_and_unverified_core(self):
        track = track_with(self.frame, self.base, self.tail)
        f = self.frame
        for value in (0., 1.8, 2., 3.):
            self.assertFalse(compact_refit(track, replace(f, raw_depth=np.full_like(f.raw_depth, value)), .025))
        for field, array in (("person_mask", np.ones_like(f.raw_depth, bool)),
                             ("depth_hint", np.full_like(f.raw_depth, 2.))):
            self.assertFalse(compact_refit(track, replace(f, **{field: array}), .025))
        raw = f.raw_depth.copy()
        raw[:, 127:129] = 2.
        self.assertFalse(compact_refit(track, replace(f, raw_depth=raw), .025))
        self.assertFalse(compact_refit(replace(track, last_motion_ns=2), f, .025))
        self.assertFalse(compact_refit(replace(track, box=replace(track.box, partial=True)), f, .025))

    def test_one_distant_sample_needs_a_second_view_covering_only_the_core(self):
        track = track_with(self.frame, self.base[100:111], self.tail[-1:])
        self.assertFalse(compact_refit(replace(track, last_seen_ns=1), self.frame, .025))
        track.last_view.surface = track.surface
        self.assertFalse(compact_refit(track, self.frame, .025))
        track.last_view.surface = cloud(self.base)
        self.assertTrue(compact_refit(track, self.frame, .025))
        self.assertEqual(len(track.xyz), 11)

    def test_remove_only_a_narrow_streak_not_an_upright_panel(self):
        spike = np.column_stack((np.linspace(.17, .20, 18), np.zeros(18), np.linspace(2.08, 2.24, 18)))
        self.frame.raw_depth[:, 109:] = 3.
        track = track_with(self.frame, self.base, spike)
        self.assertTrue(compact_refit(track, self.frame, .025))
        np.testing.assert_array_equal(track.xyz, self.base)
        spike[:, 1] = np.linspace(-.08, .08, 18)
        self.assertFalse(compact_refit(track_with(self.frame, self.base, spike), self.frame, .025))


class SharedEnds(unittest.TestCase):
    def setUp(self):
        x, y, z = np.meshgrid(np.arange(-.4, .401, .025), np.linspace(-.18, .18, 7),
                              np.linspace(0., .24, 5))
        xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        self.solid = xyz.copy()
        xyz = xyz[(xyz[:, 0] < .25) | (xyz[:, 2] <= .06)]
        self.stamp = 2_000_000_000
        self.body = self.track(1, xyz, 20)
        self.left = self.track(2, xyz[xyz[:, 0] < -.23], 10)
        self.right = self.track(3, xyz[xyz[:, 0] > .28], self.stamp)

    @staticmethod
    def track(key, xyz, last):
        surface = cloud(xyz)
        box = _fit_box(surface, 0., False)
        return Track(key, box, surface, last - 5, last, None, global_id=key,
                     state="unknown", hits=12, anchor=box)

    def review(self, body, left, right, withheld=()):
        result = Update()
        review_shared_ends([body, left, right], self.stamp, .025, withheld, result)
        return result.changed_tracks

    def test_different_neighbours_explain_both_ends_but_leave_the_middle(self):
        body = self.body
        self.assertEqual(self.review(body, self.left, self.right), {1})
        self.assertLess(body.box.size[0], .53)
        self.assertGreater(body.box.size[0], .40)
        np.testing.assert_allclose(body.box.size[1:], [.36, .24])
        self.assertGreater(body.box.center[0], 0.)
        self.assertFalse(self.review(body, self.left, self.right))

    def test_no_trim_on_partial_support_motion_or_only_one_owner(self):
        for body in (replace(self.body, support=object()), replace(self.body, last_motion_ns=5),
                     replace(self.body, combined_span=.8), replace(self.body, last_seen_ns=self.stamp),
                     replace(self.body, box=replace(self.body.box, partial=True))):
            self.assertFalse(self.review(body, self.left, self.right))
        for other in (replace(self.left, global_id=None), replace(self.left, state="moving"),
                      replace(self.left, first_seen_ns=16, last_seen_ns=19),
                      replace(self.left, surface=cloud(self.left.xyz[:10]))):
            self.assertFalse(self.review(self.body, other, self.right))
        self.assertFalse(self.review(self.body, self.left, self.right, {2}))

    def test_keep_a_shared_support_plane_or_a_genuine_bar(self):
        xyz = self.body.xyz
        broad = self.track(2, xyz[xyz[:, 0] < .04], 10)
        self.assertFalse(self.review(self.body, broad, self.right))
        solid = self.solid
        self.assertFalse(self.review(self.track(1, solid, 20), self.left,
                                     self.track(3, solid[solid[:, 0] > .28], self.stamp)))
        for scale in ((1., .18, 1.), (1., 1., .15)):
            tracks = [self.track(t.global_id, t.xyz * scale, t.last_seen_ns)
                      for t in (self.body, self.left, self.right)]
            self.assertFalse(self.review(*tracks))

    def test_two_sparse_patches_do_not_justify_removing_a_complete_end(self):
        sparse = self.track(2, self.left.xyz[self.left.xyz[:, 1] > .09], 10)
        self.assertFalse(self.review(self.body, sparse, self.right))


if __name__ == "__main__":
    unittest.main()
