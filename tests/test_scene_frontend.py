"""Regression tests for false object proposals and detached depth islands."""
import unittest
from pathlib import Path

import numpy as np
import yaml

from falhv2.map_maintainer.object_map.instance_mapping.frontend.inference import excluded_yolo_labels
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_geometry import (
    GeometrySettings, _dominant_depth_layer, clean_instances,
)
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, project_depth


class SceneFrontendTests(unittest.TestCase):
    def test_scene_filter_is_optional_and_preserves_physical_objects(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "L3_map_maintainer.yaml"
        detector = yaml.safe_load(config.read_text(encoding="utf-8"))["object_map"]["frontend"]["yolo"]
        phrases = detector["scene_labels"]
        effects = {"Glow", "lens flare", "sunshine", "home interior", "salon"}
        objects = {"light", "glow stick", "salon chair", "interior door", "floor fan"}
        self.assertEqual(excluded_yolo_labels(effects | objects, True, [], scene_labels=phrases), effects)
        self.assertEqual(excluded_yolo_labels(effects | objects, False, ["lens*"], scene_labels=phrases),
                         {"lens flare"})
        self.assertEqual(excluded_yolo_labels(effects | {"bathroom"}, True, []), {"bathroom"})

    def test_scene_phrases_match_all_words_in_custom_vocabularies(self):
        labels = {"Blue_Aura", "aura", "blue aura lamp", "蓝光", "蓝光灯", "灯", "灯 blue aura"}
        self.assertEqual(excluded_yolo_labels(labels, True, [], scene_labels=["blue aura", "蓝光"]),
                         {"Blue_Aura", "蓝光"})
        with self.assertRaises(ValueError):
            excluded_yolo_labels(labels, True, [], scene_labels="aura")

    def test_detached_layers_with_intermediate_speckles(self):
        core = np.linspace(2., 2.4, 1000)
        islands = np.r_[np.full(85, 1.55), 1.78, 2.65, 2.8, np.full(120, 3.)]
        z = np.random.default_rng(26).permutation(np.r_[core, islands])
        kept = z[_dominant_depth_layer(z)]
        self.assertTrue(np.all((kept >= 2.) & (kept <= 2.4)))
        self.assertGreaterEqual(len(kept), .99 * len(core))

    def test_slopes_balanced_layers_and_small_returns_are_preserved(self):
        for z in (np.linspace(.8, 3., 5000), np.repeat([1.5, 2.5], [300, 700]),
                  np.repeat([1., 2., 3.], [160, 680, 160]), np.r_[np.ones(9), 2.]):
            self.assertIsNone(_dominant_depth_layer(z))

    def test_depth_discontinuity_inside_connected_mask_is_trimmed_before_box_fit(self):
        depth = np.full((80, 120), 2., dtype=np.float32)
        ids = np.zeros(depth.shape, dtype=np.uint16)
        ids[10:70, 10:110] = 1
        depth[20:60, 50:70] = 2.55  # 13% inside the mask, touching no external edge.
        camera = Camera(np.array([[200., 0, 60], [0, 200., 40], [0, 0, 1.]]), np.eye(4), "map")
        cloud = project_depth(depth, np.zeros((*ids.shape, 3), np.uint8), ids, camera, (.1, 7.))
        item, = clean_instances(cloud, ids, GeometrySettings(), camera=camera, raw_depth_m=depth)
        self.assertIsNotNone(item.box)
        self.assertLess(item.box.size_xyz_m[2], .01)
        self.assertGreater(item.box.size_xyz_m[0], .95)
        self.assertEqual(len(item.xyz), 5200)
        self.assertTrue(np.all(item.xyz[:, 2] == 2.))
        self.assertGreater(depth[30, 60], 2.5)
