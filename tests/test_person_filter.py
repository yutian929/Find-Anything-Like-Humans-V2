"""Person proposals, partial silhouettes, and projection boundaries."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
from falhv2.map_maintainer.object_map.instance_mapping.frontend import pipeline
from falhv2.map_maintainer.object_map.instance_mapping.frontend.person_filter import (
    PersonMask, extend_people, pad_people, person_proposals,
)
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, Capture


class PersonFilterTests(TestCase):
    def test_fragments_require_direct_support_and_never_chain(self):
        head, legs, unrelated = np.zeros((3, 12, 32), dtype=bool)
        head[:, :10] = True
        legs[:, 9:19] = True
        unrelated[:, 18:29] = True
        reference = head.copy()
        for fragments in ([legs, unrelated], [unrelated, legs]):
            np.testing.assert_array_equal(extend_people(head, fragments, .05), head | legs)
        np.testing.assert_array_equal(head, reference)
        self.assertFalse(extend_people(np.zeros_like(head), [legs], .05).any())
        np.testing.assert_array_equal(extend_people(head, [legs], .15), head)

    def test_human_proposal_requires_a_whole_label(self):
        labels = [" Person ", "pedestrian", "child", "man", "hand", "foot", "head",
                  "mannequin", "human sculpture", "chair", "chair leg", "hand bag"]
        np.testing.assert_array_equal(person_proposals([{"label": s} for s in labels]),
                                      [True] * 7 + [False] * 5)

    def test_padding_stops_at_far_background_but_never_releases_confirmed_pixels(self):
        mask = np.zeros((12, 14), dtype=bool)
        mask[2:10, 2:8] = True
        depth = np.full(mask.shape, 2.8, dtype=np.float32)
        depth[:, 8:] = 3.96
        depth[3, 7] = 3.96
        depth[6, 8] = np.nan
        depth[8, 8] = 0
        padded = pad_people(mask, 1, depth, (.1, 7.), .12)
        self.assertTrue(padded[mask].all())
        self.assertTrue(padded[4, 1])
        self.assertFalse(padded[3, 8])
        self.assertTrue(padded[6, 8])
        self.assertTrue(padded[8, 8])
        self.assertFalse(padded[:, 9:].any())
        self.assertTrue(pad_people(mask, 1, None, (.1, 7.), .12)[3, 8])
        np.testing.assert_array_equal(pad_people(mask, 0, depth, (.1, 7.), .12), mask)

    def test_low_score_segmentation_only_completes_confirmed_people(self):
        upper, lower, other = np.zeros((3, 16, 40), dtype=np.uint8)
        upper[:, :14] = 1
        lower[:, 13:26] = 1
        other[:, 30:] = 1
        with patch("ultralytics.YOLO") as yolo:
            cfg = dict(image_size=640, confidence=.30, fragment_confidence=.05, iou_threshold=.7,
                       max_people=10, device="cpu", quantize=32)
            detector = PersonMask(__file__, cfg)
        data = Mock()
        data.cpu.return_value.numpy.return_value = np.stack([lower, upper, other])
        boxes = yolo.return_value.predict.return_value[0].boxes
        boxes.__len__.return_value = 3
        boxes.conf.tolist.return_value = [.068, .802, .11]
        yolo.return_value.predict.return_value[0].masks.data = data
        rgb = np.zeros((16, 40, 3), dtype=np.uint8)
        np.testing.assert_array_equal(detector.predict(rgb), (upper | lower).astype(bool))
        self.assertEqual(yolo.return_value.predict.call_args.kwargs['conf'], .05)
        boxes.conf.tolist.return_value = [.068, .19, .11]
        self.assertFalse(detector.predict(rgb).any())
        np.testing.assert_array_equal(detector.predict(rgb, seed=upper.astype(bool)), (upper | lower).astype(bool))

    def test_remove_human_and_clip_small_overlap_without_changing_diagnostics(self):
        cfg = load_config(system_config().l3["object_map"]).frontend
        cfg["depth"].update(raw=True, repaired=False)
        cfg["instance_refinement"]["enabled"] = False
        cfg["person"]["padding_px"] = 1
        cfg["person"]["overlap_threshold"] = 1.
        masks = np.zeros((4, 64, 96), dtype=bool)
        masks[0, 14:50, 8:18] = True
        masks[1, 10:55, 16:90] = True
        masks[3, 15:20, 9:17] = True  # This non-human proposal would be fully clipped.
        original = masks.copy()
        boxes = [dict(label=s, score=.9, xyxy=[0, 0, 95, 63]) for s in ("person", "couch", "person", "bag")]
        depth = np.full((64, 96), 2., dtype=np.float32)
        camera = Camera(np.array([[75., 0., 48.], [0., 75., 32.], [0., 0., 1.]]), np.eye(4), "map")
        capture = Capture(np.zeros((64, 96, 3), np.uint8), 1, camera, depth)
        with patch.object(pipeline, "YOLOEPFDetector") as detector, \
             patch.object(pipeline, "Sam2BoxSegmenter") as segmenter, patch.object(pipeline, "PersonMask") as person:
            detector.return_value.predict.return_value = (boxes, {})
            segmenter.return_value.predict.return_value = (masks, np.array([.7, .8, .9, .8]), {})
            # No hits from the independent segmenter. The SAM2 seed alone must suffice.
            person.return_value.predict.side_effect = lambda rgb, *, seed: seed.copy()
            result = pipeline.InstancePipeline(cfg).process(capture, "test")
        self.assertEqual([b["label"] for b in result.detections], ["couch"])
        self.assertEqual(result.summary["instances"][0]["proposal_id"], 2)
        self.assertAlmostEqual(result.summary["instances"][0]["sam2_predicted_iou"], .8)
        self.assertEqual(len(result.summary["person_filter"]["rejected_instances"]), 3)
        np.testing.assert_array_equal(result.sam2_masks, original)
        self.assertTrue(result.person_mask[14, 18])
        self.assertFalse(result.masks[:, result.person_mask].any())
        self.assertFalse(result.ids[result.person_mask].any())
        self.assertTrue(result.ids[30, 30])
        cloud = result.clouds["raw"]
        self.assertFalse(result.person_mask.flat[cloud.pixel_indices].any())
        self.assertTrue(cloud.valid_depth[result.person_mask].all())
        np.testing.assert_array_equal(cloud.depth_m, depth)

    def test_invalid_fragment_settings(self):
        for key, value in (("fragment_min_overlap", 0.), ("fragment_confidence", float("nan"))):
            cfg = system_config().l3["object_map"]
            cfg["frontend"]["person"]["yolo"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                load_config(cfg)

    def test_independent_mask_can_be_merged_after_sam_without_aliasing(self):
        detector = PersonMask.__new__(PersonMask)
        detector.cfg = {"fragment_min_overlap": .05}
        strong, weak, seed = np.zeros((3, 12, 32), dtype=bool)
        strong[:, :4] = True
        weak[:, 12:23] = True
        seed[:, 22:] = True
        detection = strong, [weak]
        before = strong.copy(), seed.copy()
        np.testing.assert_array_equal(detector.combine(detection, None), strong)
        merged = detector.combine(detection, seed)
        np.testing.assert_array_equal(merged, strong | weak | seed)
        merged[:] = False
        np.testing.assert_array_equal(strong, before[0])
        np.testing.assert_array_equal(seed, before[1])

    def test_sam_failure_drains_person_future(self):
        from types import SimpleNamespace as NS
        p = pipeline.InstancePipeline.__new__(pipeline.InstancePipeline)
        p.person = PersonMask.__new__(PersonMask)
        p.overlap_person = True
        p.person.supports_overlap = lambda: True
        p.detector = NS(device=NS(type="cuda"), predict=lambda image: ([], {}))
        p.depth_config = {"repaired": False}
        p.segmenter = Mock()
        p.segmenter.predict.side_effect = ValueError("sam failed")
        worker = Mock()
        worker.submit.return_value.result.return_value = (None, 1.)
        capture = NS(bgr=np.zeros((5, 8, 3), np.uint8))
        with patch.object(pipeline.torch.cuda, "Stream"), patch.object(pipeline.torch.cuda, "current_stream"):
            with self.assertRaisesRegex(ValueError, "sam failed"):
                p.process(capture, "test", worker=worker)
        worker.submit.return_value.result.assert_called_once_with()

    def test_unavailable_predictor_uses_serial_api(self):
        from types import SimpleNamespace as NS
        detector = PersonMask.__new__(PersonMask)
        detector.model = NS(predictor=None)
        self.assertFalse(detector.supports_overlap())
        detector.model.predictor = NS(done_warmup=True)
        self.assertFalse(detector.supports_overlap())

    def test_person_overlap_switch_is_boolean(self):
        cfg = system_config().l3["object_map"]
        cfg["frontend"]["person"]["overlap_inference"] = "false"
        with self.assertRaisesRegex(ValueError, "overlap_inference"):
            load_config(cfg)
