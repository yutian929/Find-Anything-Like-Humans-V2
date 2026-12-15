"""Independent synthetic checks for depth, reversible publication and evidence reranking."""

from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.frontend.observations import trim_range_tail
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import publication_checks
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import split_depth_layers
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import _Surface, Update
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Observation
from falhv2.map_maintainer.object_map.instance_mapping.semantics.crop_check import CropCheck


class GeometryTest(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(-.12, .12, 12), np.linspace(-.08, .08, 10))
        depth = np.full(x.size, 4., dtype=np.float32)
        depth[::5] -= .7
        points = np.c_[x.ravel(), y.ravel(), depth]
        self.raw = depth
        self.guide = np.full_like(depth, 4.)
        self.origin = np.zeros(3)
        # Rotate the optical ray onto the map X axis.
        self.obs = Observation(1, "thing", .93, Box(np.array([3.65, 0, 0]), np.array([.7, .24, .16]), 0),
                               points[:, [2, 0, 1]], np.arange(3*len(points)).reshape(-1, 3) % 255,
                               np.arange(len(points)), (0, 0, 12, 10))

    def test_only_aligned_measured_samples_remain(self):
        out = trim_range_tail(self.obs, self.origin, self.raw, self.guide)
        np.testing.assert_array_equal(out.pixels, np.where(self.raw == 4)[0])
        np.testing.assert_array_equal(out.xyz, self.obs.xyz[out.pixels])
        np.testing.assert_array_equal(out.colors, self.obs.colors[out.pixels])
        self.assertLess(out.box.size[0], .02)

    def test_no_hint_conflicting_hint_and_nearby_measurements(self):
        for hint in (None, self.raw, self.guide + .8, np.zeros_like(self.raw)):
            self.assertIs(trim_range_tail(self.obs, self.origin, self.raw, hint), self.obs)
        self.assertIs(trim_range_tail(self.obs, [2, 0, 0], self.raw, self.guide), self.obs)

    def test_oblique_surface(self):
        xyz = self.obs.xyz.copy()
        xyz[:, 0] = 4 + xyz[:, 1]*3
        oblique = replace(self.obs, xyz=xyz)
        self.assertIs(trim_range_tail(oblique, self.origin, xyz[:, 0], self.guide), oblique)

    def panel(self, k, shift=0.):
        y,z = np.meshgrid(np.linspace(-.45,.45,19), np.linspace(-.25,.25,11))
        xyz = np.c_[np.full(y.size, 4.), y.ravel()+shift, z.ravel()]
        surface = _Surface(xyz, np.full_like(xyz, 110), np.ones(len(xyz), bool))
        box = Box(np.array([4., shift, 0.]), np.array([.06,.9,.5]), 0.)
        view = NS(surface=surface, observer=self.origin, observation=NS(box=box))
        return NS(global_id=k, state='present', last_seen_ns=10**10, last_view=view,
                  box=box, xyz=xyz, surface=surface, box_review_reason=None, hits=5,
                  semantic_feature=np.array([1., 0.]))

    def test_confirmed_copy_only_and_independent_reappearance(self):
        new, old = self.panel(2), self.panel(1,.04)
        old.last_seen_ns = 1
        stamp = new.last_seen_ns
        self.assertEqual(publication_checks([old,new],stamp), {})
        old.state = "unknown"
        self.assertEqual(publication_checks([old,new],stamp), {1:"overlapping_panel"})
        old.semantic_feature = np.array([0., 1.])
        self.assertEqual(publication_checks([old,new],stamp), {})
        old.semantic_feature = new.semantic_feature
        self.assertEqual(publication_checks([old,self.panel(3,.6)],stamp), {})
        old.box_review_reason = "overlapping_panel"
        old.state = "present"
        self.assertEqual(publication_checks([old,new],stamp), {})

    def test_depth_gap_must_affect_single_and_fused_surfaces(self):
        obj = self.panel(2)
        self.assertFalse(publication_checks([obj],10**10))
        points = obj.xyz.copy()
        points[:20,0] -= 2.
        obj.xyz = points
        self.assertFalse(publication_checks([obj],10**10))
        obj.last_view.surface = _Surface(points, obj.surface.colors, obj.surface.measured)
        self.assertEqual(publication_checks([obj],10**10), {2:"inconsistent_range"})

    def sparse_layers(self):
        # A near bottle occludes part of a cushion. Both patches agree with raw depth.
        rows = np.arange(38)
        xyz = np.c_[np.where(rows < 5, 1.66, 3.), (rows % 7 - 3) * .03, (rows // 7 - 2) * .03]
        return _Surface(xyz, np.zeros_like(xyz, dtype=np.uint8), np.ones(len(rows), bool))

    def test_sparse_layers_do_not_seed_a_candidate(self):
        surface = self.sparse_layers()
        box = Box(np.array([2.33, 0., 0.]), np.array([1.34, .18, .15]), 0.)
        obs = replace(self.obs, box=box, xyz=surface.xyz, colors=surface.colors,
                      pixels=np.arange(38), mask_bbox=(0, 0, 7, 6))
        pose = np.eye(4)[:, [1, 2, 0, 3]]
        raw = np.zeros((6, 7))
        raw.flat[obs.pixels] = surface.xyz[:, 0]
        frame = NS(observations=[obs], raw_depth=raw, T_map_camera=pose, K=np.diag([100., 100., 1.]))
        self.assertEqual(_views(frame, MapTracker().config), [])

    def test_sparse_layers_in_restored_track_are_rechecked(self):
        obj = self.panel(1)
        obj.state = "occluded"
        obj.surface = self.sparse_layers()
        obj.xyz = obj.surface.xyz
        clean = obj.last_view.surface
        obj.last_view.surface = obj.surface
        obj.local_track_id, obj.key = 3, "G1"
        tracker = MapTracker()
        tracker.tracks[3] = obj
        frame = NS(stamp_ns=10**10)
        tracker.review_published_boxes(frame, Update())
        self.assertEqual(obj.box_review_reason, "inconsistent_range")
        obj.last_view.surface = clean
        tracker.review_published_boxes(frame, Update())
        self.assertIsNone(obj.box_review_reason)

    def test_keep_wide_occluded_and_continuous_surfaces_and_ignore_specks(self):
        surface = self.sparse_layers()
        wide = surface.xyz * np.array([1., 6., 1.])
        continuous = surface.xyz.copy()
        continuous[:, 0] = np.linspace(1.66, 3., len(continuous))
        for xyz in (wide, continuous):
            self.assertFalse(split_depth_layers(replace(surface, xyz=xyz), self.origin))
        self.assertFalse(split_depth_layers(replace(surface, measured=np.arange(38) >= 3), self.origin))


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=i, label='bottle', state='present', score=score, adjustments={},
                          box={'size':[.1,.1,.15]}) for i,score in [(3,.12),(4,.07)]]
        jpg = cv2.imencode('.jpg', np.zeros((60,60,3),np.uint8))[1].tobytes()
        self.images = {i:(jpg,dict(timestamp_ns=i, bbox_xyxy_px=[1,2,24,48])) for i in [3,4]}
        self.encoder = Mock()
        self.encoder.encode_text.return_value = np.ones((5,1))
        self.encoder.encode_crops.return_value = np.repeat([[.055],[.119]],3,axis=0)
        self.check = CropCheck(self.encoder,Mock(return_value=self.images))
        patches = patch('falhv2.map_maintainer.object_map.instance_mapping.semantics.crop_check._translations',
                        return_value={"果汁":"juice"})
        patches.start()
        self.addCleanup(patches.stop)

    def test_reorders_and_caches_by_exposure(self):
        self.check.adjust(self.rows,'瓶装果汁')
        self.assertEqual([r['id'] for r in self.rows if r['score'] > .1], [4])
        self.check.adjust(self.rows,'瓶装果汁')
        self.encoder.encode_crops.assert_called_once()
        self.images[4][1]['timestamp_ns'] += 1
        self.encoder.encode_crops.return_value = np.full((3,1),.13)
        self.check.adjust(self.rows,'瓶装果汁')
        self.assertEqual(self.encoder.encode_crops.call_count, 2)
        self.assertEqual(len(self.encoder.encode_crops.call_args.args[0]),3)

    def test_missing_image_or_irrelevant_query_keeps_scores(self):
        self.check.adjust(self.rows, '椅子')
        self.check.read_evidence.assert_not_called()
        self.images.pop(4)
        self.encoder.encode_crops.return_value = np.full((3,1),.055)
        self.check.adjust(self.rows,'瓶装果汁')
        self.assertEqual([r['score'] for r in self.rows],[.12,.07])

    def test_similar_scores_do_not_force_a_winner(self):
        self.encoder.encode_crops.return_value = np.full((6,1),.12)
        self.check.adjust(self.rows,'瓶装果汁')
        self.assertEqual([r['score'] for r in self.rows],[.12,.07])

    def test_one_view_above_floor_does_not_confirm_a_marginal_match(self):
        self.encoder.encode_crops.return_value = np.array([[.085],[.102],[.098],[.065],[.087],[.07]])
        self.check.adjust(self.rows, '瓶装果汁')
        self.assertLess(max(row['score'] for row in self.rows), .1)

    def test_background_dependent_crops_cannot_rescue_a_rejected_match(self):
        self.rows[0]['score'] = .089
        self.encoder.encode_crops.return_value = np.array([[.09],[.12],[.15],[.065],[.087],[.07]])
        self.check.adjust(self.rows, '瓶装果汁')
        self.assertEqual([r['score'] for r in self.rows], [.089,.07])
