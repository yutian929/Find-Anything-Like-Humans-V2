"""Check multi-object motion, occlusion guards and unambiguous re-entry."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np

from test_instance_tracking import observation, capture
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _free_space, _project
from falhv2.map_maintainer.object_map.instance_mapping.mapping.presence import confirmed_background
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.view_consistency import (
    compact_update, recover_compact, shared_motion, refit_compact, already_supported,
)


class ViewConsistency(unittest.TestCase):
    def setUp(self):
        self.cfg = TrackerConfig(refine_compact=True, check_shared_motion=True)
        self.feature = np.array([1., 0.])

    def view(self, x, shift=True, width=.18):
        f = capture(15, [observation(1, x, width=width, feature=self.feature)], 2.)
        v = _views(f, self.cfg)[0]
        if shift:
            v = replace(v, observer=v.observer + [.06, 0, 0])
        return f, v

    def track(self, width=.18):
        tr = MapTracker(self.cfg)
        for i in range(6):
            tr.update(capture(i, [observation(1, 0., width=width, feature=self.feature)], 2.))
        t = tr.tracks[1]
        t.support = None
        return t

    def group(self, xs, shift=True):
        tracks = {}
        views = []
        for i, (x, delta) in enumerate(zip(xs, [.055, .05, .06, -.06])):
            tracks[i] = SimpleNamespace(global_id=i+1, last_seen_ns=10, pending_move=None,
                                        articulation=None, last_view=self.view(x, False)[1])
            views.append(self.view(x+delta, shift)[1])
        return tracks, views

    def test_motion_of_individual_object_survives_common_drift(self):
        tracks, views = self.group([-.75, -.25, .25, .75])
        self.assertEqual(shared_motion(tracks, views, 10), {0, 1, 2})
        self.assertFalse(shared_motion(tracks, views, 9))
        tracks[0].pending_move = True
        self.assertFalse(shared_motion(tracks, views, 10))

    def test_nearby_group_or_fixed_camera_cannot_veto_moves(self):
        for xs, shift in [([-.75, -.25, .25, .75], False), ([-.18, 0, .18, .8], True)]:
            tracks, views = self.group(xs, shift)
            self.assertFalse(shared_motion(tracks, views, 10))

    def test_crop_visible_outliers_only(self):
        t = self.track()
        f, v = self.view(.045)
        surface, flags = compact_update(t, t.last_view, v, f)
        self.assertGreater(len(surface.xyz), len(t.xyz) // 2)
        self.assertLess(len(surface.xyz), len(t.xyz))
        self.assertTrue(np.array_equal(flags, v.surface.measured))
        self.assertIsNone(compact_update(t, v, v, f))

    def test_hidden_or_unmeasured_geometry_is_preserved(self):
        t = self.track()
        f, v = self.view(.045)
        for blocked in (replace(f, person_mask=np.ones_like(f.raw_depth, bool)),
                        replace(f, raw_depth=np.zeros_like(f.raw_depth)),
                        replace(f, raw_depth=f.raw_depth - .5)):
            self.assertIsNone(compact_update(t, t.last_view, v, blocked))
        partial = replace(v, observation=replace(v.observation, box=replace(v.observation.box, partial=True)))
        self.assertIsNone(compact_update(t, t.last_view, partial, f))

    def test_tiny_track_requires_appearance_and_unobstructed_return(self):
        t = self.track(.08)
        f, v = self.view(.045, width=.08)
        self.assertIs(compact_update(t, t.last_view, v, f)[0], v.surface)
        self.assertIsNone(compact_update(t, t.last_view, v, replace(f, person_mask=np.ones_like(f.raw_depth, bool))))
        changed = replace(v, feature=np.array([0., 1.]))
        self.assertIsNot(compact_update(t, t.last_view, changed, f)[0], v.surface)

    def test_reentry_is_unique_in_both_directions(self):
        t = self.track()
        f, v = self.view(.06)
        self.assertFalse(recover_compact([t], {}, {}, [v], f))
        t.left_view = True
        self.assertEqual(recover_compact([t], {}, {}, [v], f), [(0, t)])
        other = self.track()
        other.left_view = True
        self.assertFalse(recover_compact([t, other], {}, {}, [v], f))
        self.assertFalse(recover_compact([t], {}, {}, [v, v], f))
        self.assertFalse(recover_compact([t], {1: t}, {}, [v], f))
        self.assertFalse(recover_compact([t], {}, {0}, [v], f))
        self.assertFalse(recover_compact([t], {}, {}, [replace(v, feature=-self.feature)], f))
        self.assertFalse(recover_compact([t], {}, {}, [v], replace(f, person_mask=np.ones_like(f.raw_depth, bool))))

    def test_fixed_camera_needs_a_distinct_agreeing_view(self):
        track = self.track()
        f, v = self.view(.055, False)
        _, first = self.view(.055, False)
        self.assertIsNone(compact_update(track, None, v, f))
        self.assertIsNone(compact_update(track, v, v, f))
        self.assertIsNone(compact_update(track, track.last_view, v, f))
        self.assertIsNone(compact_update(track, first, replace(v, feature=-self.feature), f))
        self.assertIsNotNone(compact_update(track, first, v, f))
        track.motion_origin = first
        self.assertIsNone(compact_update(track, first, v, f))

    def test_rebuilding_requires_visible_free_space(self):
        track = self.track()
        f, v = self.view(.04, False)
        _, prev = self.view(.04, False)
        depth = f.raw_depth.copy()
        depth[:, :100] = 2.25
        seen = replace(f, raw_depth=depth)
        rebuilt, _ = compact_update(track, prev, v, seen)
        self.assertIs(rebuilt, prev.surface)
        self.assertIsNone(compact_update(track, prev, v, replace(seen, person_mask=depth > 2)))
        depth[:, :100] = 0.
        self.assertIsNone(compact_update(track, prev, v, seen))
        depth[:, :100] = 1.5
        self.assertIsNone(compact_update(track, prev, v, seen))

    def test_extended_reentry_requires_camera_baseline_and_unique_appearance(self):
        t = self.track(.14)
        t.left_view = True
        f, v = self.view(.13, False, width=.14)
        self.assertFalse(recover_compact([t], {}, {}, [v], f))
        v = replace(v, observer=v.observer + [.35, 0., 0.])
        self.assertEqual(recover_compact([t], {}, {}, [v], f), [(0, t)])
        twin = replace(v, feature=np.array([.84, .5426]))
        self.assertFalse(recover_compact([t], {}, {}, [twin], f))
        self.assertFalse(recover_compact([t], {}, {}, [v, v], f))

    def test_refit_preserves_anchor_points_and_equivalent_heading(self):
        t = self.track()
        f, v = self.view(.01)
        anchor, surface = t.anchor, t.surface
        t.box = replace(t.box, size=np.array([.25, .25, .08]), yaw=2.95)
        refit_compact(t, v, f)
        self.assertIs(surface, t.surface)
        self.assertIs(anchor, t.anchor)
        self.assertLess(max(t.box.size), .23)
        self.assertLessEqual(abs(t.box.yaw - 2.95), np.pi / 4 + 1e-8)
        frozen = t.box
        refit_compact(t, v, replace(f, person_mask=np.ones_like(f.raw_depth, bool)))
        self.assertIs(frozen, t.box)

    def test_past_motion_is_not_vetoed_by_accumulated_support(self):
        t = self.track()
        f, v = self.view(0.)
        t.motion_origin = t.last_view
        self.assertTrue(already_supported(t, v, f))
        t.last_motion_ns = f.stamp_ns - 500_000_000
        self.assertFalse(already_supported(t, v, f))

    def test_free_space_respects_neighborhood_holes_and_people(self):
        t = self.track()
        f, distant = self.view(.5)
        raw = np.full_like(f.raw_depth, 2.5)
        for blocked in (np.nan, 0., 1.8):
            raw[100, 100] = blocked
            rows = _free_space(t.surface, distant.surface, replace(f, raw_depth=raw))
            projected = _project(t.surface, f)
            y, x = np.divmod(projected.pixels, raw.shape[1])
            guarded = (abs(y - 100) <= 1) & (abs(x - 100) <= 1)
            self.assertGreater(len(rows), 0)
            self.assertFalse(np.intersect1d(projected.rows[guarded], rows).size)
        self.assertFalse(len(_free_space(t.surface, distant.surface,
                                        replace(f, raw_depth=raw, person_mask=np.ones_like(raw, bool)))))

    def test_clearance_still_requires_repeated_dual_depth(self):
        t = self.track()
        f = capture(12, [], 2.5)
        prev = capture(11, [], 2.5)
        f = replace(f, depth_hint=f.raw_depth.copy(), rgb=np.full_like(f.rgb, 210))
        p = _project(t.surface, f)
        n = len(p.rows)
        t.presence = dict(evidence="insufficient_depth")
        obs = dict(evidence="color_depth_clearance", valid=n, changed=n, passed=int(.77*n), retained=0)
        def check(now, last):
            return confirmed_background(t, p, now, last, np.ones(n, bool), np.full(n, .5), obs, self.cfg)
        self.assertTrue(check(f, prev))
        self.assertFalse(check(replace(f, depth_hint=np.zeros_like(f.depth_hint)), prev))
        self.assertFalse(check(f, replace(prev, person_mask=np.ones_like(prev.raw_depth, bool))))
        obs["retained"] = 1
        self.assertFalse(check(f, prev))
