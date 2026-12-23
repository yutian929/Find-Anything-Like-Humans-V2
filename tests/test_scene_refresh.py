"""Regression tests for sparse depth ghosts in accumulated instance surfaces."""
from dataclasses import replace
import unittest

import numpy as np

from test_instance_tracking import front_view
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig, _Surface


class SceneRefresh(unittest.TestCase):
    def setUp(self):
        self.tracker = MapTracker(TrackerConfig(refresh_surfaces=True))
        for i in range(4):
            frame = front_view(i, (-.30, .30), (.12, .68))
            self.tracker.update(frame)
        self.track = self.tracker.tracks[1]
        self.view = _views(frame, self.tracker.config)[0]
        raw = np.full_like(frame.raw_depth, 2.)
        self.frame = replace(frame, stamp_ns=frame.stamp_ns + 250_000_000, raw_depth=raw,
                             depth_hint=raw.copy(), person_mask=np.zeros(raw.shape, bool))

    def append(self, surface, points, measured):
        xyz = np.vstack((surface.xyz, points))
        return _Surface(xyz, np.zeros_like(xyz, dtype=np.uint8),
                        np.r_[surface.measured, np.full(len(points), measured, bool)])

    def test_sparse_front_ghosts_can_be_cleared_but_back_face_is_hidden(self):
        # A couple of old samples are below 1% of the model. All project
        # onto a newly measured panel at 2 m.
        t = self.track
        prior = self.append(t.surface, [[1.71, .1, .41], [1.73, .2, .39], [2.2, .1, .41]], True)
        t.surface = prior
        prune = self.tracker._fusion._prune_surface
        for obstruction in ('person', 'hole', 'occluder', 'conflict', 'raw_only'):
            f = self.frame
            if obstruction == 'person':
                f = replace(f, person_mask=np.ones_like(f.person_mask))
            if obstruction == 'hole':
                f = replace(f, raw_depth=f.raw_depth * 0)
            if obstruction == 'occluder':
                f = replace(f, raw_depth=f.raw_depth * .75)
            if obstruction == 'conflict':
                f = replace(f, depth_hint=f.raw_depth * .85)
            if obstruction == 'raw_only':
                f = replace(f, depth_hint=None)
            with self.subTest(obstruction=obstruction):
                self.assertIs(prune(t, self.view, f)[0], prior)
        kept, cleared = prune(t, self.view, self.frame)
        self.assertEqual(len(cleared), 2)
        self.assertAlmostEqual(kept.xyz[:, 0].min(), 2.)
        self.assertAlmostEqual(kept.xyz[:, 0].max(), 2.2)

    def test_single_ray_does_not_trigger_an_immediate_extent_change(self):
        prior = self.append(self.track.surface, [[1.71, .1, .41]], True)
        self.track.surface = prior
        kept, cleared = self.tracker._fusion._prune_surface(self.track, self.view, self.frame)
        self.assertIsNone(cleared)
        self.assertIs(kept, prior)

    def test_sparse_prune_waits_for_independent_compact_refit(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.refresh import refresh_region
        t = self.track
        t.surface = self.append(t.surface, [[1.71, .1, .41], [1.73, .2, .39]], True)
        t.box = t.anchor = replace(t.box, size=np.array([.12, .28, .08]))
        t.support = None
        self.assertFalse(t.has_established_extent)
        rows = np.arange(len(t.xyz)-2, len(t.xyz))
        self.assertIsNone(refresh_region(t, self.view, self.frame, rows))

    def test_repeated_repair_cannot_extend_a_measured_panel(self):
        # Padding admits a strip just outside the old plane, but those
        # samples have no raw support in either subsequent exposure.
        t = self.track
        patch = [[1.978, y, .46] for y in np.arange(-.2, .21, .035)]
        view = replace(self.view, surface=self.append(self.view.surface, patch, False))
        t.recent_geometry = view
        self.tracker._fusion.fuse_surface(t, view, self.frame)
        self.assertTrue(t.surface.measured.all())
        np.testing.assert_allclose(t.xyz[:, 0], 2.)

    def test_tall_partial_panel_can_recover_an_oblique_initial_yaw(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
        t = self.track
        x, z = np.meshgrid(np.linspace(-.7, .7, 24), np.linspace(.3, 2., 20))
        xyz = np.c_[x.ravel(), x.ravel()*.38, z.ravel()]
        t.surface = _Surface(xyz, np.zeros_like(xyz, np.uint8), np.ones(len(xyz), bool))
        t.anchor = t.box = _fit_box(t.surface, -.2, True)
        t.support = t.articulation = None
        refit = self.tracker._fusion.refit_heading
        self.assertFalse(refit(t, 1_000_000_000, changed_extent=True))
        t.hits = 30
        self.assertTrue(refit(t, 2_000_000_000, changed_extent=True))
        self.assertTrue(t.box.partial)
        self.assertLess(min(t.box.size[:2]), .06)
        self.assertGreater(max(t.box.size[:2]), 1.3)
