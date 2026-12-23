"""Complete static instances only on independent, overlapping depth measurements."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import (
    MapTracker, Track, TrackerConfig, Update, _Surface, _View,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.view_completion import reobserved_volumes


NOW = 30_000_000_000


def observation(points, distance, yaw=0., partial=False):
    xyz = points @ axes(yaw).T
    surface = _Surface(xyz, np.full(xyz.shape, 80, dtype=np.uint8), np.ones(len(xyz), bool))
    box = _fit_box(surface, yaw, partial)
    camera = np.array([0., -distance, 1.]) @ axes(yaw).T
    return _View(SimpleNamespace(box=box), surface, np.ones(1, bool), np.array([1., 0.]),
                 camera, np.array([0., 1., 0.]) @ axes(yaw).T)


def scene(angle=0., narrow=False):
    rng = np.random.default_rng(53)
    body = rng.uniform([-.22, -.14, .2], [.22, .14, .96], (850, 3))
    outer = rng.uniform([-.4, -.3, .2], [.4, .3, .96], (500, 3))
    repeat = np.vstack([body[::2] + .004, outer])
    if narrow:
        body, repeat = repeat, body
    tracks = {}
    for num, view in enumerate((observation(body, 1.5, angle),
                                observation(repeat, 2. if narrow else 4., angle)), 1):
        box = view.observation.box
        first, last = (1, NOW) if num == 1 else (10_000_000_000, 18_000_000_000)
        tracks[num] = Track(num, box, view.surface, first, last, view, global_id=num,
                            anchor=box, state='present' if num == 1 else 'out_of_view',
                            hits=9, semantic_feature=view.feature)
    return tracks


def pairs(tracks, separate=lambda *_: False):
    return [(a.key, b.key) for a, b, _ in reobserved_volumes(tracks.values(), NOW, separate)]


class ViewCompletionTests(TestCase):
    def test_reobservation_keeps_identity_without_importing_distant_noise(self):
        for angle in (-1.05, 0., 1.3):
            for narrow in (True, False):
                with self.subTest(angle=angle, narrow=narrow):
                    tracker = MapTracker(TrackerConfig(refresh_surfaces=True, complement_views=True))
                    tracks = tracker.tracks = scene(angle, narrow)
                    self.assertEqual(pairs(tracks), [('G1', 'G2')])
                    old = tracks[1].surface
                    update = Update(assignments={8: 'G1'})
                    tracker._join_revisits(SimpleNamespace(stamp_ns=NOW, T_map_camera=np.eye(4)), {}, update)
                    self.assertEqual(update.changed_tracks, {1, 2})
                    self.assertEqual(update.assignments, {8: 'G1'})
                    self.assertEqual(tracker.aliases, {'G2': 'G1'})
                    self.assertEqual(tracks[1].last_seen_ns, NOW)
                    d = old.measured_tree.query(tracks[1].xyz)[0]
                    self.assertTrue((d > .001).any())
                    self.assertLess(d.max(), .045)

    def test_reject_movement_conflicts_ambiguous_and_restored_tracks(self):
        for key, change in ((2, dict(last_motion_ns=3)), (1, dict(negative_hits=2)),
                            (2, dict(state='absent')), (2, dict(resume_pending=True)),
                            (1, dict(first_seen_ns=NOW - 1)), (2, dict(semantic_feature=np.array([0., 1.])))):
            tracks = scene()
            tracks[key] = replace(tracks[key], **change)
            self.assertEqual(pairs(tracks), [])
        self.assertEqual(pairs(scene(), lambda *_: True), [])
        tracks = scene()
        tracks[3] = replace(tracks[2], global_id=3, local_track_id=3)
        self.assertEqual(pairs(tracks), [])
        tracks = scene()
        tracks[2].last_view.cell_support = np.empty(0, bool)
        self.assertEqual(pairs(tracks), [])

    def test_old_overlap_alone_does_not_prove_a_current_match(self):
        tracks = scene()
        view = tracks[1].last_view
        view.surface = replace(view.surface, xyz=view.surface.xyz + [.55, .0, .0])
        self.assertEqual(pairs(tracks), [])
        tracks = scene()
        view = tracks[2].last_view
        view.surface = replace(view.surface, measured=np.zeros(len(view.surface.xyz), bool))
        self.assertEqual(pairs(tracks), [])


def continuation(angle=0., detached=False, floor=False):
    rng = np.random.default_rng(86)
    body = rng.uniform([-.21, -.085, .47], [.21, .085, .82], (700, 3))
    post = rng.uniform([.16, -.03, .14], [.20, .03, .35 if detached else .50], (140, 3))
    lower = np.vstack((post, post * [-1, 1, 1]))
    # A separate object under the body can recur in both masks.
    other = rng.uniform([-.05, -.05, .22], [.05, .05, .3], (85, 3))
    points = np.vstack((body, lower, other))
    if floor:
        base = .02 if floor == "noisy" else .11
        points = np.vstack((points, rng.uniform([-.25, -.15, base], [.25, .15, .13], (450, 3))))
    seed = observation(body, .9, angle, partial=True)
    box = seed.observation.box
    a = observation(points, 2., angle)
    b = observation(points + [.001, 0., .001], 1.7, angle)
    track = Track(1, box, seed.surface, 1, NOW-1, a, global_id=1, anchor=box, state='present',
                  hits=10, recent_geometry=a)
    return track, b


def integrate(track, view, *, person=False, complement=True):
    config = TrackerConfig(refresh_surfaces=True, complement_views=complement, prune_free_space=False)
    frame = SimpleNamespace(stamp_ns=NOW, T_map_camera=np.eye(4), K=np.eye(3),
                            person_mask=np.ones((40, 40), bool) if person else None)
    return MapTracker(config)._fusion.fuse_surface(track, view, frame)


class MeasuredContinuationTests(TestCase):
    def test_complete_a_clipped_body_but_exclude_the_disconnected_neighbour(self):
        for angle in (-.75, 0., 1.15):
            with self.subTest(angle=angle):
                track, view = continuation(angle)
                old_height = track.box.size[2]
                self.assertEqual(integrate(track, view), "extent_expanded")
                self.assertGreater(track.box.size[2], old_height + .23)
                self.assertFalse(track.box.partial)
                below = track.xyz[track.xyz[:, 2] < .40] @ axes(angle)
                self.assertGreater((below[:, 0] < -.15).sum(), 12)
                self.assertGreater((below[:, 0] > .15).sum(), 12)
                self.assertTrue((abs(below[:, 0]) > .15).all())
                self.assertLess(view.surface.measured_tree.query(below @ axes(angle).T)[0].max(), 1e-6)

    def test_no_growth_on_person_motion_floor_detachment_or_unconfirmed_depth(self):
        for case in ("disabled", "motion", "person", "floor", "noisy", "detached", "single", "unmeasured",
                     "same_view", "pending"):
            with self.subTest(case=case):
                track, view = continuation(detached=case == "detached", floor=case if case in ("floor", "noisy") else False)
                prior = track.recent_geometry
                if case == "motion":
                    track.last_motion_ns = 100
                elif case == "pending":
                    track.pending_move = (view, NOW)
                elif case == "single":
                    prior.surface = track.surface
                elif case == "unmeasured":
                    view.surface = replace(view.surface, measured=view.surface.xyz[:, 2] > .45)
                elif case == "same_view":
                    prior.observer = view.observer
                seed = track.surface
                self.assertIsNone(integrate(track, view, person=case == "person", complement=case != "disabled"))
                self.assertIs(seed, track.surface)

    def test_end_on_patch_uses_the_visible_width_and_rejects_a_narrow_seam(self):
        rng = np.random.default_rng(19)
        body = rng.uniform([-.21, -.095, .47], [.21, .095, .82], (800, 3))
        end = body[body[:, 0] < -.075]
        post = rng.uniform([-.21, -.065, .14], [-.17, .065, .50], (120, 3))
        for angle in (-1.1, 0., .7):
            for narrow in (False, True):
                with self.subTest(angle=angle, narrow=narrow):
                    seed = observation(body, .9, angle, partial=True)
                    box = seed.observation.box
                    points = np.vstack((end, post))
                    if narrow:
                        points[:, 1] *= .15
                    a = observation(points, 2., angle)
                    b = observation(points + [.001, 0., .001], 1.7, angle)
                    for view, distance in ((a, 2.), (b, 1.7)):
                        view.observer = np.array([-distance, .06, 1.]) @ axes(angle).T
                        view.forward = axes(angle)[:, 0]
                    track = Track(1, box, seed.surface, 1, NOW - 1, a, global_id=1, anchor=box, state='present',
                                  hits=10, recent_geometry=a)
                    change = integrate(track, b)
                    if narrow:
                        self.assertIsNone(change)
                        self.assertIs(track.surface, seed.surface)
                    else:
                        self.assertEqual(change, "extent_expanded")
                        self.assertGreater(track.box.size[2], .6)
