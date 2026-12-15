"""Regression tests for the optional object-independent scoring path."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, load_config
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response, vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics import general, verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch, SnapshotSearch, matched_ids
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot
from test_label_vectors import track


def row(gid, value=.1, state="present"):
    return dict(id=gid, state=state, label="part" + str(gid), score=value, view_mean=value)


class GeneralSearchTests(TestCase):
    def setUp(self):
        self.vec = np.eye(1, 768, dtype=np.float32)
        target = track(4, "bottle cap", .9)
        target.features = [self.vec[0].copy()]
        target.feature_confidences = [.8]
        self.tracker = SimpleNamespace(tracks={4: target, 7: track(7, "table", .7)})
        self.encoder = SimpleNamespace(options=SimpleNamespace(model=verify.MODEL),
                                       encode_text=Mock(return_value=self.vec))
        self.search = LiveSearch(self.encoder)
        self.search.publish(self.tracker, load_geometry=False)
        self.text = "一瓶白桌上的红盖水瓶"

    def test_config_and_request_flags_are_boolean_and_opt_in(self):
        cfg = system_config().l3["object_map"]
        cfg["semantic_search"].pop("general_search", None)
        self.assertFalse(load_config(cfg).search.general_search)
        for flag in (1, "false", None):
            cfg["semantic_search"]["general_search"] = flag
            with self.assertRaisesRegex(ValueError, "general_search"):
                load_config(cfg)
            with self.assertRaisesRegex(ValueError, "general_search"):
                self.search.rank_text(self.text, general_search=flag)
            for fn, field in ((search_response, "text"), (vector_query_response, "query")):
                with self.assertRaisesRegex(ValueError, "general_search"):
                    fn(self.search, {field: self.text, "general_search": flag})

    def test_raw_phrase_no_attribute_or_relation_parsing_on_both_http_paths(self):
        with (patch.object(verify, "parse", side_effect=AssertionError),
              patch.object(verify, "rerank", side_effect=AssertionError)):
            a = search_response(self.search, dict(text=self.text, general_search=True))
            b = vector_query_response(self.search, dict(query=self.text), SearchOptions(general_search=True))
        self.assertEqual(a, b)
        self.assertEqual(a["threshold"], .10)
        self.assertEqual(a["method"], general.METHOD)
        self.assertEqual(a["matched_ids"], [4])
        self.assertIsNone(a["results"][1]["score"])
        self.encoder.encode_text.assert_called_once_with(self.text)

    def test_opt_out_restores_legacy_verifier_and_override_stays_local(self):
        options = SearchOptions(general_search=True)
        a = search_response(self.search, dict(text="cup", general_search=False), options)
        b = search_response(self.search, dict(text="cup", threshold=.13), options)
        self.assertEqual((a["method"], b["method"]), (verify.METHOD, general.METHOD))
        self.assertEqual((a["threshold"], b["threshold"]), (.12, .13))

    def test_disabled_bank_never_loads_either_source_and_pinned_map_is_used(self):
        pinned = self.search.index
        self.search.publish(SimpleNamespace(tracks={}), load_geometry=False)
        with (patch.object(verify, "_bank", side_effect=AssertionError),
              patch.object(general, "_image_bank", side_effect=AssertionError)):
            item, = self.search.rank_text(self.text, general_search=True, index=pinned, use_label_vectors=False)
            self.assertIsNone(item["label_similarity"])
            self.assertEqual(self.search.rank_text(self.text, general_search=True), [])
        self.assertEqual(item["id"], 4)

    def test_absent_does_not_compete_and_missing_bank_is_safe(self):
        a, b = row(1), row(2, .25, state="absent")
        with patch.object(verify, "affinities", return_value={"part2": .8}):
            general.rerank([a, b], self.vec[0], {}, fallback=False)
        self.assertEqual(a["adjustments"]["competition"], 0.)
        with patch.object(verify, "_bank", return_value=None):
            result = general.rerank([row(1)], self.vec[0], {})
        self.assertAlmostEqual(result[0]["score"], .09)

    def test_bounded_fallback_and_no_fallback_when_detector_agrees(self):
        features = {i: self.vec for i in range(15)}
        items = [row(i) for i in reversed(features)]
        with (patch.object(general, "_image_bank", return_value=True),
              patch.object(general, "_nearest_words", side_effect=lambda keys: dict.fromkeys(keys, "other")) as word,
              patch.object(verify, "affinities", return_value={"part0": .1, "other": .15})):
            general.rerank(items, self.vec[0], features)
            self.assertEqual(list(word.call_args.args[0]), list(range(8)))
            self.assertEqual([r["id"] for r in items], list(features))
            self.assertEqual([r["id"] for r in items if "visual_word" in r], list(range(8)))
        with (patch.object(general, "_image_bank", side_effect=AssertionError),
              patch.object(verify, "affinities", return_value={"part0": .81})):
            general.rerank([row(0)], self.vec[0], features)

    def test_same_id_new_view_does_not_reuse_initial_word(self):
        general._words.clear()
        self.addCleanup(general._words.clear)
        mat = np.eye(2, 768, dtype=np.float32)
        with (patch.object(general, "_image_bank", return_value=(mat, ("first", "second"))),
              patch.object(general, "_lookup", wraps=general._lookup) as lookup):
            for i in (0, 1, 1):
                words = general._fallback_words([dict(row(4), supported_score=.12)],
                                                {4: mat[i:i+1]}, {"part4": .1})
                self.assertEqual(words[4], ("first", "second")[i])
        self.assertEqual(lookup.call_count, 2)

    def test_batch_agrees_with_single_lookups_including_ties_and_shared_keys(self):
        general._words.clear()
        self.addCleanup(general._words.clear)
        rng = np.random.default_rng(4)
        mat = rng.normal(size=(23, 768)).astype(np.float32)
        mat[-1] = mat[0]
        names = tuple(map(str, range(len(mat))))
        batch = [x.tobytes() for x in mat[:7]] + [mat[0].tobytes()]
        expected = {i: general._lookup(mat, names, [k])[k] for i, k in enumerate(batch)}
        with (patch.object(general, "_image_bank", return_value=(mat, names)),
              ThreadPoolExecutor(max_workers=4) as pool):
            for actual in pool.map(general._nearest_words, [dict(enumerate(batch))] * 12):
                self.assertEqual(actual, expected)
        self.assertEqual(len(general._words), 7)
        self.assertEqual(expected[7], "0")

    def test_all_stored_views_and_strict_threshold(self):
        target = self.tracker.tracks[4]
        target.features = list(np.eye(4, 768, dtype=np.float32))
        target.feature_confidences = [.8] * 4
        self.search.publish(self.tracker, load_geometry=False)
        item, = self.search.rank_text("x", general_search=True, use_label_vectors=False)
        self.assertAlmostEqual(item["view_mean"], .25)
        self.assertAlmostEqual(item["score"], .6 * item["visual_score"] + .4 * .25 - .01)
        self.assertEqual(matched_ids([item], item["score"]), [])

    def test_saved_and_live_agree_and_global_disable_wins(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_snapshot(path, self.tracker)
            (path / "summary.json").write_text(json.dumps({"textregion": {"model": verify.MODEL}}))
            saved = SnapshotSearch(path)
            with patch.object(saved, "_encode_prompts", self.encoder.encode_text):
                a = self.search.rank_text(self.text, general_search=True)
                self.assertEqual(a, saved.rank_text(self.text, general_search=True))
            result = search_response(self.search, dict(text="x", general_search=True, verify_matches=True),
                                     SearchOptions(verify_matches=False))
            self.assertNotIn("adjustments", result["results"][0])
