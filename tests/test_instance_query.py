import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import SnapshotSearch, query_snapshot
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import _merge_features, _remember_feature
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import REFERENCE_SAMPLING
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, load_config
from falhv2.config import load_config as load_system_config


class SemanticMemoryTests(TestCase):
    def test_track_merge_preserves_the_weighted_sample_and_full_history_direction(self):
        def empty_track():
            return SimpleNamespace(features=[], feature_priorities=[], feature_confidences=[],
                                   feature_sum=None, semantic_feature=None)

        single, first, second = empty_track(), empty_track(), empty_track()
        rng = np.random.default_rng(42)
        confidence_by_view = {}
        for stamp in range(300):
            feature = rng.standard_normal(4).astype(np.float32)
            feature /= np.linalg.norm(feature)
            observation = SimpleNamespace(mask_bbox=(0, 0, 60 + stamp, 45), local_id=1,
                                          confidence=stamp / 300, box=SimpleNamespace(partial=stamp % 2 == 0))
            confidence_by_view[feature.tobytes()] = observation.confidence
            view = SimpleNamespace(feature=feature, observation=observation)
            _remember_feature(single, view, stamp)
            _remember_feature(first if stamp < 150 else second, view, stamp)
        _merge_features(first, second)
        self.assertEqual(len(first.features), 64)
        self.assertEqual(sorted(first.feature_priorities), sorted(single.feature_priorities))
        expected = sorted(zip(single.feature_priorities, single.features), key=lambda entry: entry[0])
        actual = sorted(zip(first.feature_priorities, first.features), key=lambda entry: entry[0])
        np.testing.assert_array_equal([v for _, v in actual], [v for _, v in expected])
        for track in (single, first):
            self.assertEqual(track.feature_confidences,
                             [confidence_by_view[view.tobytes()] for view in track.features])
        np.testing.assert_allclose(single.semantic_feature, first.semantic_feature, atol=1e-6)

    def test_merge_preserves_views_without_historical_detector_confidence(self):
        def one_view(vector, priority):
            feature = np.array(vector, dtype=np.float32)
            return SimpleNamespace(features=[feature], feature_priorities=[priority],
                                   feature_sum=feature.copy(), semantic_feature=feature.copy())

        for retire_old in (False, True):
            old = one_view([1, 0], 0.3)
            new = one_view([0, 1], 0.2)
            new.feature_confidences = [0.82]
            keeper, retired = (new, old) if retire_old else (old, new)
            _merge_features(keeper, retired)
            self.assertEqual(len(keeper.features), 2)
            ordered = sorted(zip(keeper.feature_priorities, keeper.feature_confidences))
            self.assertEqual(ordered[0], (0.2, 0.82))
            self.assertTrue(np.isnan(ordered[1][1]))


class SnapshotSearchTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        records = [
            dict(id=gid, key=f"G{gid}", state=state, label="", box={}, presence={}, features=key)
            for gid, state, key in [
                (1, "present", "reference"), (2, "present", "other"),
                (3, "absent", "history"), (4, "present", "invalid"),
            ]
        ]
        (self.path / "map.json").write_text(json.dumps({
            "schema_version": 1, "arrays": "instances.npz", "instances": records,
            "semantic_reference_sampling": REFERENCE_SAMPLING,
        }), encoding="utf-8")
        np.savez(self.path / "instances.npz", reference=[[2, 0], [0, 3]], other=[[-1, 0], [1, 1]],
                 history=[[4, 0]], invalid=[[0, 0], [np.nan, 0]])

    def test_http_rejects_image_query(self):
        with self.assertRaisesRegex(ValueError, "text query"):
            search_response(SnapshotSearch(self.path), {"instance_id": 1})

    def test_text_cli_filters_unscored_and_reuses_ranking(self):
        with patch.object(SnapshotSearch, "_encode_text", return_value=np.array([[1.0, 0.0]])) as encode:
            self.assertEqual([row["id"] for row in query_snapshot(self.path, "chair")], [1, 2])
            search = SnapshotSearch(self.path)
            search.rank_text("chair")
            rows = search.rank_text("chair", include_absent=True, include_unscored=True)
            self.assertEqual([row["id"] for row in rows], [3, 1, 2, 4])
            self.assertEqual(rows[0]["score"], 1.0)
            self.assertEqual(rows[1]["score"], 0.5)
            self.assertEqual(encode.call_count, 2)

    def test_text_rejects_a_lone_outlier_and_keeps_a_single_view_searchable(self):
        np.savez(self.path / "instances.npz", reference=[[1, 0], [-1, 0], [-1, 0]],
                 other=[[3, 4], [3, 4]], history=[[1, 0]], invalid=[[0, 0]])
        with patch.object(SnapshotSearch, "_encode_text", return_value=np.array([[1.0, 0.0]])):
            result = search_response(SnapshotSearch(self.path), {"text": "chair", "include_absent": True})
        self.assertEqual(result["method"], "top_two_view_cosine_mean")
        self.assertEqual(result["matched_ids"], [3, 2])
        self.assertAlmostEqual(result["results"][1]["score"], 0.6)
        self.assertEqual(result["results"][2]["score"], 0.0)

    def test_templates_encode_raw_and_localized_descriptions_in_one_batch(self):
        search = SnapshotSearch(self.path)
        for text in ("马克杯", "mug"):
            with patch.object(search, "_encode_prompts",
                              return_value=np.array([[1, 0], [0, 1], [0, 1]])) as encode:
                vector = search._encode_text(text, True)
            prompts = encode.call_args.args[0]
            self.assertEqual(prompts[0], text)
            self.assertEqual(len(prompts), 3)
            self.assertTrue(all(text in prompt for prompt in prompts))
            self.assertEqual("照片" in prompts[1], text == "马克杯")
            np.testing.assert_allclose(vector, [[1 / np.sqrt(5), 2 / np.sqrt(5)]])

    def test_new_template_subjects_share_articles_and_single_object_classifiers(self):
        from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import CONFIDENCE_ADJUSTED_TOP_TWO

        search = SnapshotSearch(self.path)
        # Existing snapshots keep their recorded prompt convention.
        with patch.object(search, "_encode_prompts", return_value=np.ones((3, 2))) as old:
            search._encode_text("a chair", True)
        self.assertEqual(old.call_args.args[0][0], "a chair")
        search.text_method = CONFIDENCE_ADJUSTED_TOP_TWO
        for original, subject in (("a chair", "chair"), (" An  office chair ", "office chair"),
                                  ("THE black mug", "black mug"), ("一把椅子", "椅子"),
                                  ("一台 3D打印机", "3D打印机"), ("一把手电筒", "手电筒"),
                                  ("一对椅子", "一对椅子"), ("一套桌椅", "一套桌椅"),
                                  ("一台", "一台"), ("a", "a"), ("the", "the"),
                                  ("一个个纸箱", "一个个纸箱"), ("一本正经", "一本正经")):
            with self.subTest(original=original):
                with patch.object(search, "_encode_prompts", return_value=np.ones((3, 2))) as primary:
                    search._encode_text(original, True)
                with patch.object(search, "_encode_detail_prompts", return_value=np.ones((3, 2))) as detail:
                    search._encode_text(original, True, detail=True)
                prompts = primary.call_args.args[0]
                self.assertEqual(prompts, detail.call_args.args[0])
                self.assertEqual(prompts[0], subject)
                self.assertNotIn("of a a ", prompts[1])
        with patch.object(search, "_encode_prompts", return_value=np.ones((1, 2))) as raw:
            search._encode_text("a chair", False)
        raw.assert_called_once_with("a chair")

    def test_relative_detector_confidence_reranks_text_matches(self):
        path = self.path / "map.json"
        snapshot = json.loads(path.read_text())
        for record in snapshot["instances"]:
            record["feature_confidences"] = record["key"] + "_conf"
        path.write_text(json.dumps(snapshot))
        # Weak 0.126 would originally win. After the deduction the two strong
        # views win with 0.125 and 0.124. Add an invalid row to test alignment.
        cosines = np.array([0.126, 0.125, 0.124, 0, 0, 0, 0, 0])
        views = np.stack([cosines, np.sqrt(1 - cosines ** 2)], axis=1)
        confidence = np.array([0.1, 0.8, 0.8, 0.1, 0.2, 0.3, 0.6, 0.9])
        np.savez(self.path / "instances.npz", reference=np.insert(views, 1, [0, 0], axis=0),
                 G1_conf=np.insert(confidence, 1, np.nan), other=views[:7], G2_conf=confidence[:7],
                 history=views, G3_conf=confidence[:-1], invalid=views, G4_conf=confidence * np.nan)
        search = SnapshotSearch(self.path)
        with patch.object(search, "_encode_text", return_value=np.array([[1.0, 0.0]])):
            result = search_response(search, {"text": "chair", "include_absent": True, "threshold": 0.125})
        self.assertEqual(result["method"], "confidence_adjusted_top_two_view_cosine_mean")
        self.assertEqual(result["matched_ids"], [2, 3, 4])
        rows = {r["id"]: r for r in result["results"]}
        self.assertAlmostEqual(rows[1]["score"], 0.1245)
        for row in rows.values():
            self.assertAlmostEqual(row["raw_score"], 0.1255)
        for gid in (2, 3, 4):
            self.assertEqual(rows[gid]["score"], rows[gid]["raw_score"])

    def test_legacy_sparse_view_snapshot_preserves_best_view_scores(self):
        path = self.path / "map.json"
        snapshot = json.loads(path.read_text())
        del snapshot["semantic_reference_sampling"]
        path.write_text(json.dumps(snapshot))
        search = SnapshotSearch(self.path)
        with patch.object(SnapshotSearch, "_encode_text", return_value=np.array([[1.0, 0.0]])) as encode:
            default = search_response(search, {"text": "chair"})
            result = search_response(search, {"text": "chair", "threshold": 0.9})
        encode.assert_called_once_with("chair", False)
        self.assertEqual(default["threshold"], 0.10)
        self.assertEqual(result["method"], "raw_cosine")
        self.assertEqual(result["matched_ids"], [1])

    def test_map_defaults_and_explicit_query_and_config_overrides(self):
        search = SnapshotSearch(self.path)
        settings = load_config(load_system_config().l3["object_map"]).search
        with patch.object(SnapshotSearch, "_encode_text", return_value=np.array([[1.0, 0.0]])) as encode:
            self.assertEqual(search_response(search, {"text": "chair"}, settings)["threshold"], 0.12)
            encode.assert_called_with("chair", True)
            query_snapshot(self.path, "mug")
            encode.assert_called_with("mug", True)
            custom = SearchOptions(use_templates=False, text_threshold=0.25)
            self.assertEqual(search_response(search, {"text": "chair"}, custom)["threshold"], 0.25)
            encode.assert_called_with("chair", False)
            result = search_response(search, {"text": "box", "threshold": 0.0, "use_templates": True}, custom)
            self.assertEqual(result["threshold"], 0.0)
            encode.assert_called_with("box", True)
        for key in ("threshold", "use_templates"):
            with self.assertRaises(ValueError):
                search_response(search, {"text": "chair", key: None})

    def test_geometry_only_does_not_load_text_encoder(self):
        snapshot_path = self.path / "map.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        for row in snapshot["instances"]:
            row["features"] = None
        snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
        result = search_response(SnapshotSearch(self.path), {"text": "chair"})
        self.assertEqual(result["scored_count"], 0)
        self.assertTrue(all(row["score"] is None for row in result["results"]))
