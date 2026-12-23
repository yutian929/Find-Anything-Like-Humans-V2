"""Tall solids with two observed sides can have a diagonal minimum-area box."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.box_review import (
    loses_face_support, upright_candidate, upright_fits,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes, union_extent
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import (
    decode_arrays, encode_arrays, restore_track, track_arrays, track_record,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import (
    MapTracker, Track, TrackerConfig, Update, _Surface, _View,
)


def solid(number=1, noise=.023, offset=0.):
    rng = np.random.default_rng(number)
    xyz = rng.uniform(-.30, .30, size=(2400, 3))
    xyz[:1200, 0] = -.30
    xyz[1200:, 1] = .30
    xyz[:, :2] += rng.normal(0., noise, (len(xyz), 2))
    xyz[:, 1] += offset
    xyz[:, 2] = .8 + xyz[:, 2] * 2.4
    xyz = xyz @ axes(np.deg2rad(-12.)).T
    surface = _Surface(xyz, np.zeros_like(xyz), np.ones(len(xyz), bool))
    box = _fit_box(surface, np.deg2rad(32.), False)
    view = _View(SimpleNamespace(box=box), surface, np.zeros(1, bool), None, np.zeros(3))
    return Track(number, box, surface, 0, 100, view, global_id=number, hits=20, state="present", anchor=box)


class UprightTests(TestCase):
    def test_fused_l_faces_beat_diagonal_and_preserve_height_and_cloud(self):
        obj = solid()
        tracker = MapTracker(TrackerConfig(refresh_surfaces=True))
        tracker.tracks[1] = obj
        old, points = obj.box, obj.xyz.copy()
        update = Update()
        tracker.review_published_boxes(SimpleNamespace(stamp_ns=100), update)
        self.assertEqual(update.changed_tracks, {1})
        self.assertIs(obj.anchor, obj.box)
        self.assertAlmostEqual(np.degrees(obj.box.yaw), -12., delta=4.)
        self.assertEqual(obj.box.size[2], old.size[2])
        self.assertEqual(obj.box.center[2], old.center[2])
        np.testing.assert_array_equal(obj.xyz, points)
        self.assertTrue(loses_face_support(obj, old.yaw))
        self.assertEqual(list(upright_fits([obj])), [])

    def test_no_motion_partial_panel_or_inferred_points(self):
        obj = solid()
        self.assertTrue(upright_candidate(obj))
        for change in (dict(pending_move=object()), dict(articulation=object()), dict(hits=3),
                       dict(box=replace(obj.box, partial=True)), dict(settling_geometry=True),
                       dict(surface=replace(obj.surface, measured=np.zeros(len(obj.xyz), bool)))):
            self.assertFalse(upright_candidate(replace(obj, **change)))

    def test_single_vertical_plane_cannot_suggest_two_sides(self):
        obj = solid()
        obj.surface.xyz[:, 0] = 0.
        self.assertEqual(list(upright_fits([obj])), [])

    def test_noisy_side_uses_only_an_adjacent_supported_heading(self):
        clean = solid()
        noisy = solid(2, .065, -.75)
        distant = solid(3, .065, -2.)
        self.assertEqual(list(upright_fits([noisy])), [])
        fitted = {t.local_track_id: box for t, box in upright_fits([noisy, distant, clean])}
        self.assertEqual(set(fitted), {1, 2})
        self.assertEqual(fitted[1].yaw, fitted[2].yaw)

    def test_ordinary_fusion_after_checkpoint_keeps_measured_footprint(self):
        tracker = MapTracker(TrackerConfig(refresh_surfaces=True, prune_free_space=False))
        obj = solid()
        tracker.tracks[1] = obj
        tracker.review_published_boxes(SimpleNamespace(stamp_ns=100), Update())
        original = obj.box
        obj = restore_track(1, 1, json.loads(json.dumps(track_record(obj))),
                            decode_arrays(encode_arrays(track_arrays(obj))))
        for stamp in (1, 2, 3):
            before = obj.geometry_revision
            view = replace(obj.last_view, observation=replace(obj.last_view.observation, box=obj.box))
            tracker._fusion.fuse_surface(obj, view, SimpleNamespace(stamp_ns=stamp * 10**9))
            if stamp == 2:
                self.assertGreater(obj.geometry_revision, before)
            self.assertAlmostEqual(obj.box.yaw, original.yaw)
            fitted = _fit_box(obj.surface, original.yaw, False, upright=True)
            expected = union_extent(original, fitted, partial=False)
            np.testing.assert_allclose(obj.box.size[:2], expected.size[:2], atol=1e-7)
            np.testing.assert_allclose(obj.box.center[:2], expected.center[:2], atol=1e-7)

    def test_measured_expansion_survives_but_inferred_strip_does_not(self):
        obj = solid()
        yaw = next(upright_fits([obj]))[1].yaw
        base = _fit_box(obj.surface, yaw, False, upright=True)
        points = obj.xyz[:250].copy()
        points += .85 * axes(yaw)[:, 0]
        xyz = np.vstack((obj.xyz, points))
        mask = np.arange(len(xyz)) < len(obj.xyz)
        extension = _Surface(xyz, np.zeros_like(xyz), mask)
        inferred = _fit_box(extension, yaw, False, upright=True)
        np.testing.assert_allclose(inferred.size[:2], base.size[:2])
        measured = replace(extension, measured=np.ones(len(xyz), bool))
        grown = _fit_box(measured, yaw, False, upright=True)
        self.assertGreater(grown.size[0], base.size[0] + .16)

    def test_disconnected_horizontal_rails_do_not_define_two_faces(self):
        rails = solid()
        xyz = rails.xyz.copy()
        xyz[:, 2] *= .10
        xyz[1200:, 2] += 1.4
        rails.surface = replace(rails.surface, xyz=xyz)
        rails.box = rails.anchor = _fit_box(rails.surface, rails.box.yaw, False)
        self.assertTrue(upright_candidate(rails))
        self.assertEqual(list(upright_fits([rails])), [])

    def test_half_cylinder_does_not_establish_a_measured_corner(self):
        arc = solid()
        rng = np.random.default_rng(4)
        xyz = arc.xyz.copy()
        angles = np.pi * rng.uniform(.25, 1.25, len(xyz))
        xyz[:, :2] = .30 * np.stack([np.cos(angles), np.sin(angles)], 1)
        xyz[:, :2] += rng.normal(0., .04, (len(xyz), 2))
        arc.surface = replace(arc.surface, xyz=xyz)
        arc.box = arc.anchor = _fit_box(arc.surface, np.deg2rad(39.), False)
        self.assertTrue(upright_candidate(arc))
        self.assertEqual(list(upright_fits([arc])), [])

    def test_rotated_neighbor_does_not_inherit_a_heading(self):
        other = solid(4, .06)
        xyz = other.xyz @ axes(np.deg2rad(15.)).T - .71 * axes(np.deg2rad(-12.))[:, 1]
        other.surface = replace(other.surface, xyz=xyz)
        other.box = other.anchor = _fit_box(other.surface, np.deg2rad(42.), False)
        self.assertTrue(upright_candidate(other))
        self.assertEqual([t.local_track_id for t, _ in upright_fits([other, solid()])], [1])

    def test_rotated_and_translated_faces_generalize_across_axis_swaps(self):
        for degrees in (-103., -38., 32., 56., 112.):
            with self.subTest(angle=degrees):
                obj = solid()
                xyz = obj.xyz @ axes(np.deg2rad(degrees)).T + np.array([3.2, -1.8, 0.])
                obj.surface = replace(obj.surface, xyz=xyz)
                obj.box = obj.anchor = _fit_box(obj.surface, np.deg2rad(32. + degrees), False)
                fit = next(upright_fits([obj]))[1]
                error = (np.degrees(fit.yaw) - (degrees - 12.) + 45.) % 90. - 45.
                self.assertLess(abs(error), 3.)
