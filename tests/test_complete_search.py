"""Complete sets at a strict threshold, from both snapshots and live publications."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
import numpy as np
from falhv2.capabilities.vector_search import service
from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, load_config
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response, vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics import consistency, verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import (
    LiveSearch,
    SnapshotSearch,
    query_snapshot,
)
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot
from test_label_vectors import track


class CompleteSearchTests(TestCase):
    def setUp(self):
        self.vec = np.eye(1, 768, dtype=np.float32)
        self.encoder = SimpleNamespace(
            options=SimpleNamespace(model=verify.MODEL), encode_text=Mock(return_value=self.vec)
        )
        tracks = {i: track(i, "cup", i * 0.4) for i in range(1, 56)}
        for i, item in tracks.items():
            if i == 54:
                item.state = "absent"
            if i != 55:
                item.features = [np.roll(self.vec[0], int(i == 53))]
                item.feature_confidences = [0.82]
        self.tracker = SimpleNamespace(tracks=tracks)
        self.live = LiveSearch(self.encoder)
        self.live.publish(self.tracker, load_geometry=False)
        self.opt = SearchOptions(complete_search=True)

    def test_no_implicit_cap_even_above_support_budget_and_no_unscored_results(self):
        with patch.object(verify, "parse", side_effect=AssertionError):
            a = search_response(self.live, {"text": "cup"}, self.opt)
            b = vector_query_response(self.live, {"query": "cup", "complete_search": True})
        self.assertEqual(a, b)
        self.assertEqual((a["eligible_count"], a["scored_count"]), (54, 53))
        self.assertEqual(a["method"], consistency.METHOD)
        self.assertEqual(a["matched_ids"], list(range(1, 53)))
        self.assertEqual([r["id"] for r in a["results"]], a["matched_ids"])
        self.encoder.encode_text.assert_called_once_with("cup")
        self.assertTrue(all(0.1 < r["score"] <= 1.0 for r in a["results"]))

    def test_ties_are_excluded_limits_explicit_and_legacy_preserved(self):
        q = {"query": "cup"}
        self.assertEqual(
            len(vector_query_response(self.live, q, SearchOptions(general_search=True))["results"]), 5
        )
        limited = vector_query_response(self.live, dict(q, top_k=3), self.opt)
        self.assertEqual(limited["matched_ids"], [1, 2, 3])
        tied = vector_query_response(self.live, dict(q, threshold=limited["results"][0]["score"]), self.opt)
        self.assertEqual((tied["matched_ids"], tied["results"]), ([], []))

    def test_saved_live_and_pinned_results_match(self):
        pinned = self.live.index
        self.live.publish(SimpleNamespace(tracks={}), load_geometry=False)
        self.assertEqual(self.live.rank_text("cup", complete_search=True), [])
        rows = self.live.rank_text("cup", complete_search=True, index=pinned)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            write_snapshot(p, self.tracker)
            (p / "summary.json").write_text(json.dumps({"textregion": {"model": verify.MODEL}}))
            with patch.object(SnapshotSearch, "_encode_prompts", self.encoder.encode_text):
                self.assertEqual(SnapshotSearch(p).rank_text("cup", complete_search=True), rows)
                self.assertEqual(query_snapshot(p, "cup", complete_search=True), rows[:52])
                self.assertEqual(len(query_snapshot(p, "cup", general_search=True)), 10)

    def test_invalid_flags_and_disabled_bank(self):
        with patch.object(verify, "_bank", side_effect=AssertionError):
            result = search_response(self.live, dict(text="cup", use_label_vectors=False), self.opt)
            self.assertEqual(len(result["results"]), 52)
        settings = system_config().l3["object_map"]
        settings["semantic_search"].pop("complete_search", None)
        self.assertFalse(load_config(settings).search.complete_search)
        for bad in ("false", 1, None):
            settings["semantic_search"]["complete_search"] = bad
            with self.assertRaisesRegex(ValueError, "complete_search"):
                load_config(settings)
            with self.assertRaisesRegex(ValueError, "complete_search"):
                self.live.rank_text("cup", complete_search=bad)
            with self.assertRaisesRegex(ValueError, "complete_search"):
                vector_query_response(self.live, dict(query="cup", complete_search=bad))

    def test_rotated_containment_includes_height(self):
        a = dict(center=[0.0, 0.0, 0.0], size=[0.2, 0.3, 0.4], yaw=0.54)
        b = dict(center=[0.0, 0.0, 0.0], size=[0.8, 0.7, 0.8], yaw=-0.21)
        self.assertAlmostEqual(consistency.containment(a, b), 1.0, places=5)
        self.assertAlmostEqual(consistency.containment(a, dict(b, center=[0.0, 0.0, 0.4])), 0.5, places=5)
        self.assertEqual(consistency.containment(a, dict(b, center=[0.0, 0.0, 1.0])), 0.0)
        self.assertEqual(consistency.containment(a, dict(b, center=[0.0, 1.0, 0.0])), 0.0)
        self.assertEqual(consistency.containment(dict(a, size=[0.0, 0.1, 0.1]), b), 0.0)

    def test_only_persistent_larger_instance_penalizes_nested_fragment(self):
        small, large = self.tracker.tracks[1], self.tracker.tracks[2]
        small.box.size[:] = large.box.size * 0.25
        small.box.center[:] = large.box.center
        large.features *= 6
        large.feature_confidences *= 6
        for state, expected in (("present", -0.1), ("absent", 0.0)):
            large.state = state
            self.live.publish(SimpleNamespace(tracks={1: small, 2: large}), load_geometry=False)
            out = self.live.rank_text("cup", complete_search=True, include_absent=True)
            by_id = {row["id"]: row for row in out}
            self.assertAlmostEqual(by_id[1]["adjustments"]["fragment"], expected, places=5)

    def test_l4_vector_success_uses_matches_and_handles_backend_errors(self):
        with patch.object(service, "urlopen") as req:
            for ids, expected in (([0], True), ([], False)):
                data = {"matched_ids": ids, "results": [{"id": 0}], "success": not expected}
                req.return_value.__enter__.return_value.read.return_value = json.dumps(data).encode()
                self.assertIs(service.query_vectors({}, "cup", export=False)["success"], expected)
            for exc, status in ((URLError("offline"), "object_map_offline"),
                                (HTTPError("http://localhost/", 400, "bad query", {}, None), "error")):
                req.side_effect = exc
                result = service.query_vectors({}, "cup", export=False)
                self.assertEqual(result["status"], status)
                self.assertIs(result["success"], False)

    def test_l4_passes_only_requested_limit(self):
        with patch.object(service, "urlopen") as req:
            req.return_value.__enter__.return_value.read.return_value = b"{}"
            for cfg, limit, want in (
                ({}, None, None),
                ({"default_top_k": 5}, None, 5),
                ({"default_top_k": None}, None, None),
                ({"default_top_k": None}, 2, 2),
            ):
                service.query_vectors(cfg, "cup", top_k=limit, export=False)
                sent = json.loads(req.call_args.args[0].data)
                self.assertEqual(sent.get("top_k"), want)
                self.assertEqual("top_k" in sent, want is not None)

    def test_consensus_requires_several_similar_supporters_and_no_existing_recovery(self):
        def sample(gid):
            return dict(
                id=gid,
                label="object",
                score=0.14,
                prior_score=0.14,
                supported_score=0.10,
                label_similarity=0.62,
                adjustments=dict(peer=0.0, fragment=0.0, context=0.0, alternative=0.0, competition=0.0),
            )

        def run(n, received=False):
            candidate = sample(40)
            candidate.update(score=0.05, prior_score=0.05)
            candidate["adjustments"].update(competition=-0.038, peer=0.02 if received else 0.0)
            items = [sample(i) for i in range(n)] + [candidate]
            consistency._refine(items, lambda _: self.vec[0], None)
            return candidate["score"]

        self.assertLess(run(1), 0.1)
        self.assertGreater(run(2), 0.1)
        self.assertEqual(run(3, True), 0.05)

    def test_nearby_distinct_labels_trigger_context_check_without_propagation(self):
        def run(distance):
            rows = [
                dict(
                    id=i,
                    score=score,
                    prior_score=score,
                    supported_score=score,
                    label=label,
                    label_similarity=sim,
                    adjustments=dict(peer=0.0, fragment=0.0, context=0.0, alternative=0.0, competition=0.0),
                )
                for i, score, label, sim in [(0, 0.17, "object", 0.61), (1, 0.113, "other", 0.20)]
            ]

            def bounds(item):
                return np.array([distance * item["id"], 0.0, 0.0]), 0.3, 1.0

            consistency._refine(rows, None, bounds)
            return [a["score"] for a in rows]

        self.assertEqual(run(1.0), [0.17, 0.113])
        self.assertLess(run(0.08)[1], 0.10)

    def test_snapshot_preload_reuses_encoder_without_inference(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            write_snapshot(p, self.tracker)
            (p / "summary.json").write_text(json.dumps({"textregion": {"model": verify.MODEL}}))
            saved = SnapshotSearch(p)
            with patch.object(saved, "_load_text_encoder") as load:
                saved.prepare_text()
                saved.prepare_text()
                load.assert_called_once_with("textregion")
                load.return_value.prepare_tokenizer.assert_called()
                load.return_value.encode_text.assert_not_called()
                self.assertFalse(saved._text_cache)
