"""The label bank is optional and each request can opt out independently."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from falhv2.config import load_config as load_system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, load_config
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response, vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.semantics import verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch, SnapshotSearch
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot


def track(gid, label, height):
    box = Box(np.array([0., 0., height]), np.array([.25, .25, .2]), 0.)
    xyz = np.zeros((50, 3))
    xyz[:, 2] = np.linspace(height - .1, height + .1, len(xyz))
    return SimpleNamespace(global_id=gid, key=f"G{gid}", state="present", label=label,
                           box=box, xyz=xyz, colors=np.tile(np.uint8([245, 20, 20]), (len(xyz), 1)),
                           presence={}, hits=1, last_seen_ns=1, features=[], feature_confidences=[])


class LabelVectorTests(TestCase):
    def setUp(self):
        target, table = track(1, "bottle cap", .9), track(2, "desk", .7)
        query = np.eye(1, 768, dtype=np.float32)
        target.features = [query[0].copy()]
        target.feature_confidences = [.8]
        self.tracker = SimpleNamespace(tracks={1: target, 2: table})
        self.encoder = SimpleNamespace(options=SimpleNamespace(model=verify.MODEL),
                                       encode_text=Mock(return_value=query))
        self.search = LiveSearch(self.encoder)
        self.search.publish(self.tracker, load_geometry=False)
        self.text = "红桌上的红盖水瓶"

    def test_legacy_config_defaults_to_enabled_and_rejects_non_boolean_flags(self):
        cfg = load_system_config().l3["object_map"]
        search = cfg["semantic_search"]
        search.pop("use_label_vectors", None)
        self.assertTrue(load_config(cfg).search.use_label_vectors)
        search["use_label_vectors"] = False
        self.assertFalse(load_config(cfg).search.use_label_vectors)
        for invalid in (0, "false", None):
            search["use_label_vectors"] = invalid
            with self.assertRaisesRegex(ValueError, "use_label_vectors"):
                load_config(cfg)
            for handler, key in ((search_response, "text"), (vector_query_response, "query")):
                with self.assertRaisesRegex(ValueError, "use_label_vectors"):
                    handler(self.search, {key: self.text, "use_label_vectors": invalid})
            with self.assertRaisesRegex(ValueError, "use_label_vectors"):
                self.search.rank_text(self.text, use_label_vectors=invalid)

    def test_no_bank_access_preserves_parts_support_and_pinned_index(self):
        previous = self.search.index
        self.search.publish(SimpleNamespace(tracks={}), load_geometry=False)
        with (patch.object(verify, "affinities") as compare,
              patch.object(verify, "rerank", wraps=verify.rerank) as rerank):
            hit, = self.search.rank_text(self.text, index=previous, use_label_vectors=False)
            compare.assert_not_called()
            self.assertIs(rerank.call_args.kwargs["views"], previous.features)
        self.assertIsNone(hit["label_similarity"])
        self.assertLess(hit["adjustments"]["part_only"], 0)
        self.assertGreater(hit["adjustments"]["support"], 0)

    def test_viewer_only_mapper_applies_config_without_loading_models(self):
        from falhv2.map_maintainer.object_map.instance_mapping.algorithm import InstanceMapAlgorithm
        from falhv2.map_maintainer.object_map.instance_mapping.debug import search_viewer

        cfg = load_config(load_system_config().l3["object_map"])
        settings = SearchOptions(viser_enabled=True, use_label_vectors=False)
        engine = InstanceMapAlgorithm(replace(cfg, search=settings, rerun=replace(cfg.rerun, mode="off"),
                                              map_database=replace(cfg.map_database, enabled=False)))
        engine.frontend = object()
        with patch.object(search_viewer, "open_search") as viewer, engine:
            self.assertIs(viewer.call_args.args[0], engine.search)
            self.assertFalse(engine.search.use_label_vectors)
            self.assertTrue(engine.search.verification)

    def test_consensus_uses_visual_history_without_the_label_bank(self):
        strong, weak = self.tracker.tracks.values()
        strong.features *= 10
        strong.feature_confidences *= 10
        other = strong.features[0].copy()
        other[:2] = [.2, np.sqrt(.96)]
        weak.features = [other]
        weak.feature_confidences = [.8]
        self.search.publish(self.tracker, load_geometry=False)
        with patch.object(verify, "affinities") as compare:
            top, tail = self.search.rank_text("cup", use_label_vectors=False)
            compare.assert_not_called()
        self.assertEqual([top["id"], tail["id"]], [1, 2])
        self.assertLess(tail["adjustments"]["consensus"], 0.)

    def test_live_and_saved_search_cannot_override_disabled_label_bank(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_snapshot(path, self.tracker)
            (path / "summary.json").write_text(json.dumps({"textregion": {"model": verify.MODEL}}))
            saved = SnapshotSearch(path, use_label_vectors=False)
            live = LiveSearch(self.encoder, use_label_vectors=False)
            live.publish(self.tracker, load_geometry=False)
            with (patch.object(saved, "_encode_prompts", self.encoder.encode_text),
                  patch.object(verify, "affinities") as compare):
                rows = live.rank_text(self.text, use_label_vectors=True)
                self.assertEqual(rows, saved.rank_text(self.text, use_label_vectors=True))
                self.assertIsNone(rows[0]["label_similarity"])
                compare.assert_not_called()

    def test_http_cannot_force_either_disabled_option_on(self):
        with patch.object(verify, "affinities") as compare:
            for handler, key in ((search_response, "text"), (vector_query_response, "query")):
                payload = {key: self.text, "use_label_vectors": True, "verify_matches": True}
                result = handler(self.search, payload, SearchOptions(use_label_vectors=False))
                self.assertIsNone(result["results"][0]["label_similarity"])
                self.assertIn("adjustments", result["results"][0])
                result = handler(self.search, payload, SearchOptions(verify_matches=False))
                self.assertNotIn("adjustments", result["results"][0])
            compare.assert_not_called()

    def test_both_http_paths_share_one_cached_text_without_sharing_request_flags(self):
        def request(index):
            handler, key = ((search_response, "text"), (vector_query_response, "query"))[index % 2]
            payload = {key: self.text}
            if index % 4 < 2:
                payload["use_label_vectors"] = False
            result = handler(self.search, payload)
            return result["results"][0]["label_similarity"] is not None

        with (patch.object(verify, "affinities", return_value={"bottle cap": .4}),
              ThreadPoolExecutor(max_workers=4) as pool):
            self.assertEqual(list(pool.map(request, range(12))), [False, False, True, True] * 3)
        self.encoder.encode_text.assert_called_once()
