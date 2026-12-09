from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
from falhv2.config import load_config as load_system_config
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot
from falhv2.map_maintainer.object_map.instance_mapping.algorithm import InstanceMapAlgorithm
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import _keep_reference, _merge_features
from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import DUAL_MODEL_TOP_TWO, LiveSearch, SnapshotSearch
from falhv2.map_maintainer.object_map.instance_mapping.semantics.session import EncoderSession
from test_instance_tracking import observation


class DetailSearchTests(TestCase):
    @skipUnless(find_spec("torch"), "Requires the optional PyTorch runtime")
    def test_detail_encoder_has_its_own_switch_and_settings(self):
        config = load_config(load_system_config().l3["object_map"])
        self.assertTrue(config.textregion_detail.model.is_absolute())
        self.assertFalse(config.textregion_detail.enabled)
        with patch("falhv2.map_maintainer.object_map.instance_mapping.semantics.encoder.SemanticEncoder") as create:
            session = EncoderSession(config.textregion, config.textregion_detail)
            with self.assertRaisesRegex(ValueError, "disabled"):
                session.encode_detail_text("chair")
            create.assert_not_called()
            detail = replace(config.textregion_detail, enabled=True, device="cpu", dtype="fp32",
                             resize_method="multi_resolution", scale=(640, 480),
                             mask_sampling="bilinear", pooling="textregion")
            session = EncoderSession(config.textregion, detail)
            session.encode_detail_text("chair")
            create.assert_called_once_with(detail.model, device="cpu", dtype="fp32", resize_method="multi_resolution",
                                           scale=(640, 480), mask_sampling="bilinear", pooling="textregion")

    def test_detail_interval_counts_primary_semantic_frames(self):
        config = load_config(load_system_config().l3["object_map"])
        config = replace(config, textregion=replace(config.textregion, every=2),
                         textregion_detail=replace(config.textregion_detail, enabled=True, every=3),
                         tracking={"consolidate_instances": False, "prune_free_space": False})
        packet = SimpleNamespace(frame_id=0, timestamp_ns=1)
        capture = SimpleNamespace(raw_depth_m=np.zeros((4, 4)),
                                  camera=SimpleNamespace(K=np.eye(3), target_from_camera=np.eye(4)))
        result = SimpleNamespace(rgb=np.zeros((4, 4, 3)), masks=np.ones((1, 4, 4)), person_mask=None)
        encoder = Mock()
        encoder.encode.return_value = np.array([[1, 0]])
        encoder.encode_detail.return_value = np.array([[1, 0, 0]])
        algorithm = InstanceMapAlgorithm(config)
        algorithm.encoder = encoder
        with patch("falhv2.map_maintainer.object_map.instance_mapping.algorithm.collect_observations",
                   return_value=([observation(1, 0)], None)):
            frames = [algorithm._observation_frame(packet, capture, result, i)[0] for i in range(8)]
        self.assertEqual([f.index for f in frames if f.observations[0].feature is not None], [0, 2, 4, 6])
        self.assertEqual([f.index for f in frames if f.observations[0].detail_feature is not None], [0, 6])

    @skipUnless(find_spec("torch"), "Requires the optional PyTorch runtime")
    def test_saved_detail_search_uses_its_own_text_precision(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_snapshot(directory, SimpleNamespace(tracks={}))
            (directory / "summary.json").write_text(json.dumps({"textregion": {"model": "primary", "dtype": "bf16"},
                "textregion_detail": {"model": "detail", "dtype": "fp32"}}), encoding="utf-8")
            search = SnapshotSearch(directory, device="cpu")
            with patch("falhv2.map_maintainer.object_map.instance_mapping.semantics.encoder.SemanticEncoder") as create:
                search._encode_detail_prompts("chair")
            create.assert_called_once_with(directory / "detail", device="cpu", dtype="fp32", text_only=True)

    def test_live_and_saved_scores_use_independent_views_and_cache_both_text_encodings(self):
        def track(gid, cosines, details):
            features = [np.array([v, np.sqrt(1 - v * v)], np.float32) for v in cosines]
            return SimpleNamespace(global_id=gid, key=f"G{gid}", state="present", label="",
                                   hits=len(features), last_seen_ns=10, presence={},
                                   box=Box(np.zeros(3), np.ones(3), 0), xyz=np.zeros((2, 3)),
                                   colors=np.zeros((2, 3), np.uint8), features=features,
                                   detail_features={i: np.array(v, np.float32) for i, v in enumerate(details)},
                                   feature_confidences=[0.05, 0.1] + [0.9] * (len(features) - 2))

        first = track(1, [0.5, 0.4] + [0.1] * 6, [[0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]])
        # Only one valid detail view after filtering, so this track uses its primary score.
        second = track(2, [0.3, 0.3], [[1, 0, 0], [np.nan, 0, 0]])
        tracker = SimpleNamespace(tracks={1: first, 2: second})
        encoder = Mock()
        encoder.encode_text.return_value = np.array([[1, 0]], np.float32)
        encoder.encode_detail_text.return_value = np.array([[1, 0, 0]], np.float32)
        live = LiveSearch(encoder)
        live.publish(tracker)
        payload = {"text": "chair", "use_templates": False}
        with ThreadPoolExecutor(max_workers=4) as queries:
            responses = list(queries.map(lambda _i: search_response(live, payload), range(4)))
        response = responses[0]
        self.assertTrue(all(result == response for result in responses))
        one, two = response["results"]
        self.assertEqual(response["method"], DUAL_MODEL_TOP_TWO)
        self.assertAlmostEqual(one["primary_score"], 0.445)
        self.assertAlmostEqual(one["detail_score"], 1.0)
        self.assertAlmostEqual(one["score"], 0.875 * 0.445 + 0.125)
        self.assertAlmostEqual(one["raw_score"], 0.875 * 0.45 + 0.125)
        self.assertIsNone(two["detail_score"])
        self.assertAlmostEqual(two["score"], 0.3)
        search_response(live, payload)
        encoder.encode_text.assert_called_once_with("chair")
        encoder.encode_detail_text.assert_called_once_with("chair")
        with TemporaryDirectory() as tmp:
            write_snapshot(Path(tmp), tracker)
            saved = SnapshotSearch(tmp)
            with (patch.object(saved, "_encode_prompts", encoder.encode_text),
                  patch.object(saved, "_encode_detail_prompts", encoder.encode_detail_text)):
                self.assertEqual(search_response(saved, payload), response)
        del first.detail_features
        live.publish(tracker)
        search_response(live, {"text": "different", "use_templates": False})
        self.assertEqual(encoder.encode_detail_text.call_count, 2)

    def test_replacement_and_merge_keep_detail_attached_to_the_selected_reference(self):
        def bank():
            return SimpleNamespace(features=[], feature_priorities=[], feature_confidences=[],
                                   detail_features={}, feature_sum=np.ones(2), semantic_feature=None)

        left, right = bank(), bank()
        for i in range(90):
            feature = np.array([i, 1], np.float32)
            detail = np.array([i, 2, 3], np.float32) if i % 4 else None
            _keep_reference(left if i < 70 else right, feature, -i, 0.8, detail)
        _merge_features(left, right)
        self.assertEqual(len(left.features), 64)
        for slot, feature in enumerate(left.features):
            self.assertEqual(slot in left.detail_features, bool(feature[0] % 4))
            if slot in left.detail_features:
                self.assertEqual(feature[0], left.detail_features[slot][0])
