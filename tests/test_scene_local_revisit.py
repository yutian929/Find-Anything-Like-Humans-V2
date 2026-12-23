"""Cross-view corrections need a distinct local landmark and a measured patch."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.local_revisit import registered_fragments
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import (
    MapTracker, Track, TrackerConfig, Update, _Surface, _View,
)


NOW = 30_000_000_000


def scene(angle=0.):
    rng = np.random.default_rng(45)
    base = rng.uniform([.27, -.04, .80], [.35, .04, .98], (80, 3))
    panel = rng.uniform([-.35, -.01, .81], [.19, .01, 1.07], (500, 3))
    end = panel[panel[:, 0] > .10][::2]
    top = rng.uniform([-.53, -.22, .77], [.53, .22, .80], (1250, 3))
    leg = rng.uniform([.44, -.16, .20], [.49, -.12, .77], (145, 3))
    part = np.vstack([top[top[:, 0] > .32], leg])
    leg[:, 0] -= .93
    tracks = {}
    for i, (label, points) in enumerate(zip(('ref', 'ref', 'device', 'device', 'bench', 'bench'),
                                             (base, base, panel, end, np.vstack([top, leg]), part)), 1):
        new = i % 2 == 0
        xyz = (points + [0., .13 * new, 0.]) @ axes(angle).T
        surface = _Surface(xyz, np.zeros_like(xyz), np.ones(len(xyz), bool))
        box = _fit_box(surface, angle, i == 5)
        camera = np.array([0., 2. if new else -1., 1.5]) @ axes(angle).T
        view = _View(SimpleNamespace(box=box), surface, np.zeros(1, bool), None, camera)
        before, after = (10, 14) if new else (1, 30)
        tracks[i] = Track(i, box, surface, before * 10**9, after * 10**9, view, global_id=i,
                          anchor=box, state='occluded' if new else 'present', hits=5 if new else 20,
                          labels=Counter({label: 5}), semantic_feature=np.array([1., 0.]))
    return tracks


def pairs(tracks, separate=lambda *_: False):
    return [(a.global_id, b.global_id) for a, b, *_ in registered_fragments(tracks.values(), NOW, separate)]


class LocalRevisitTests(TestCase):
    def test_local_translation_only_and_new_vertical_support(self):
        for angle in (-1.2, 0., .55, 2.):
            with self.subTest(angle=angle):
                tracker = MapTracker(TrackerConfig(refresh_surfaces=True))
                tracks = tracker.tracks = scene(angle)
                self.assertEqual(pairs(tracks), [(3, 4), (5, 6)])
                ref, panel = tracks[1].xyz.copy(), tracks[3].box
                update = Update(assignments={8: "G3"})
                frame = SimpleNamespace(stamp_ns=NOW, T_map_camera=np.eye(4))
                tracker._join_revisits(frame, {}, update)
                self.assertEqual(update.changed_tracks, {3, 4, 5, 6})
                self.assertEqual(tracker.aliases, {"G4": "G3", "G6": "G5"})
                self.assertEqual(update.assignments, {8: "G3"})
                np.testing.assert_array_equal(ref, tracks[1].xyz)
                np.testing.assert_array_equal(panel.size, tracks[3].box.size)
                local = tracks[5].xyz @ axes(angle)
                for sign in (-1, 1):
                    self.assertGreater(np.count_nonzero((sign * local[:, 0] > .4) & (local[:, 2] < .65)), 25)
                self.assertEqual(tracks[5].last_seen_ns, NOW)
                self.assertEqual(pairs(tracks), [])

    def test_no_single_body_motion_coexistence_or_ambiguous_neighbour(self):
        for key, change in ((2, dict(last_motion_ns=1)), (3, dict(negative_hits=1)),
                            (4, dict(state="absent")), (3, dict(first_seen_ns=NOW-1)),
                            (4, dict(semantic_feature=np.array([0., 1.])))):
            tracks = scene()
            tracks[key] = replace(tracks[key], **change)
            self.assertEqual(pairs(tracks), [])
        for duplicate in (1, 3):
            tracks = scene()
            tracks[7] = replace(tracks[duplicate], global_id=7, local_track_id=7)
            self.assertEqual(pairs(tracks), [])
        self.assertEqual(pairs(scene(), lambda a, b: a.key == 'G3'), [])
        tracks = scene()
        del tracks[2]
        self.assertEqual(pairs(tracks), [])

    def test_depth_must_improve_and_match_a_separate_measured_patch(self):
        tracks = scene()
        part = tracks[4]
        part.surface = replace(part.surface, measured=np.zeros(len(part.xyz), bool))
        self.assertEqual(pairs(tracks), [])
        tracks = scene()
        part = tracks[4]
        part.surface = replace(part.surface, xyz=part.xyz-[0., .13, 0.])
        self.assertEqual(pairs(tracks), [])
        tracks = scene()
        tracks[4].last_view.observer = tracks[3].last_view.observer
        self.assertEqual(pairs(tracks), [])

    def test_cleared_reference_only_validates_shift_without_resurrection(self):
        tracks = scene()
        for key in (2, 4):
            tracks[key].state = 'absent'
            tracks[key].presence = dict(evidence='visible_behind', absence_checks=3)
        self.assertEqual(pairs(tracks), [(5, 6)])
        tracks[4].presence = dict(evidence='visible_behind', absence_checks=1)
        self.assertEqual(pairs(tracks), [])

    def test_direct_measured_end_without_anchor_requires_matching_top(self):
        tracks = scene()
        body, part = tracks[5], tracks[6]
        part.surface = replace(part.surface, xyz=part.xyz - [0., .13, 0.])
        part.box = _fit_box(part.surface, 0., True)
        two = {5:body, 6:part}
        self.assertEqual(pairs(two), [(5, 6)])
        self.assertEqual(pairs(two, lambda *_: True), [])
        part.surface = replace(part.surface, xyz=part.xyz + [0., 0., .14])
        self.assertEqual(pairs(two), [])

    def test_sparse_edge_needs_both_landmark_and_dense_support(self):
        tracks = scene()
        patch = tracks[4]
        xyz = patch.xyz[:9].copy()
        # A one-sided landmark can overestimate the translation by a voxel.
        xyz[:, 1] -= .025
        patch.surface = _Surface(xyz, np.zeros_like(xyz), np.ones(len(xyz), bool))
        self.assertEqual(pairs(tracks), [(3, 4), (5, 6)])
        self.assertEqual(pairs({k: v for k, v in tracks.items() if k != 6}), [])
        self.assertEqual(pairs({k: v for k, v in tracks.items() if k != 2}), [])
        other = xyz.copy()
        other[0, 2] += .45
        patch.surface = replace(patch.surface, xyz=other)
        self.assertEqual(pairs(tracks), [])
