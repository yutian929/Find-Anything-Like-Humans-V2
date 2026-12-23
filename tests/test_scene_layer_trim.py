"""Correct a compact object's mixed-depth surface without shaving real back faces."""

from dataclasses import replace
import unittest

import numpy as np

from test_instance_tracking import front_view
from falhv2.map_maintainer.object_map.instance_mapping.mapping.layer_trim import trim_background_layer
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box, _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import FaceMotion, PlanarFace
from falhv2.map_maintainer.object_map.instance_mapping.mapping.surface_fusion import SurfaceFusion
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, TrackerConfig, _Surface


class SceneLayerTrim(unittest.TestCase):
    def setUp(self):
        self.config = TrackerConfig(refresh_surfaces=True)
        near = front_view(4, (-.04, .04), (.39, .54), distance=1.80)
        far = front_view(4, (.06, .11), (.41, .50), distance=2.06)
        self.frame = replace(near, raw_depth=np.minimum(near.raw_depth, far.raw_depth),
                             observations=[near.observations[0], replace(far.observations[0], local_id=2)])
        self.view, other = _views(self.frame, self.config)
        xyz = np.vstack((self.view.surface.xyz, other.surface.xyz))
        colors = np.vstack((self.view.surface.colors, other.surface.colors))
        surface = _Surface(xyz, colors, np.ones(len(xyz), bool))
        box = _fit_box(surface, 0., False)
        self.track = Track(1, box, surface, 0, 1, self.view, global_id=1, hits=8, anchor=box,
                           recent_geometry=self.view)

    def test_fusion_trims_only_the_far_layer_and_updates_the_anchor(self):
        self.track.free_cells[(1, 2, 3)] = 1
        event = SurfaceFusion(self.config).fuse_surface(self.track, self.view, self.frame)
        self.assertEqual(event, "surface_pruned")
        self.assertFalse(self.track.free_cells)
        np.testing.assert_allclose(self.track.xyz[:, 0], 1.80)
        self.assertLess(max(self.track.anchor.size[:2]), .10)
        self.assertEqual(self.track.geometry_revision, 2)

    def test_reset_unverified_plane_only_and_preserve_verified_or_moving_faces(self):
        box = self.track.box
        face = PlanarFace(box, box.center, np.array([1., 0., 0.]), box.size[0], box.size[2])
        for motion in (FaceMotion(face, verified=True), FaceMotion(face, side=1, angle=.3)):
            self.track.articulation = motion
            self.assertIsNone(trim_background_layer(self.track, self.view, self.frame, self.config))
        self.track.articulation = FaceMotion(face)
        self.track.face_checked_anchor = box
        self.assertEqual(SurfaceFusion(self.config).fuse_surface(self.track, self.view, self.frame), "surface_pruned")
        self.assertIsNone(self.track.articulation)
        self.assertIsNone(self.track.face_checked_anchor)

    def test_pruning_switches_are_respected(self):
        for config in (replace(self.config, refresh_surfaces=False), replace(self.config, prune_free_space=False)):
            with self.subTest(config=config):
                kept, cleared = SurfaceFusion(config)._prune_surface(self.track, self.view, self.frame)
                self.assertIsNone(cleared)
                self.assertIs(kept, self.track.surface)

    def test_do_not_cut_an_occluded_or_uncertain_back_face(self):
        frame = self.frame
        front, rear = frame.observations
        raw = frame.raw_depth.copy()
        raw.flat[rear.pixels] = 0.
        for title, changed in (
                ("occluded", replace(frame, observations=[front])),
                ("completed depth", replace(frame, raw_depth=raw, depth_hint=frame.raw_depth)),
                ("person", replace(frame, person_mask=raw == 0.)),
                ("same mask", replace(frame, observations=[front, replace(rear, mask_bbox=front.mask_bbox)])),
                ("partial", replace(frame, observations=[front, replace(rear, box=replace(rear.box, partial=True))]))):
            with self.subTest(title=title):
                self.assertIsNone(trim_background_layer(self.track, self.view, changed, self.config))

    def test_keep_an_elongated_object_with_a_continuous_middle(self):
        prior = self.track.surface
        x, z = np.meshgrid(np.arange(1.825, 2.05, .025), np.linspace(.40, .53, 4))
        middle = np.column_stack((x.ravel(), np.full(x.size, .03), z.ravel()))
        xyz = np.vstack((prior.xyz, middle))
        self.track.surface = _Surface(xyz, np.zeros_like(xyz, np.uint8), np.ones(len(xyz), bool))
        self.assertIsNone(trim_background_layer(self.track, self.view, self.frame, self.config))

    def test_skip_motion_and_unconfirmed_tracks(self):
        for track in (replace(self.track, settling_geometry=True), replace(self.track, global_id=None),
                      replace(self.track, pending_move=(self.view, 1)), replace(self.track, hits=1)):
            self.assertIsNone(trim_background_layer(track, self.view, self.frame, self.config))
