"""L3 spatial queries with a synthetic map and deterministic text vectors."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response, vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics import verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch, SearchIndex


QUESTION = "离冰箱最近的杯子"
OPTIONS = dict(use_templates=False, include_absent=False, use_relations=True, use_label_vectors=False)
ROUTES = ((search_response, "text"), (vector_query_response, "query"))


def encode(prompts):
    if isinstance(prompts, str):
        prompts = [prompts]
    # The sentence and noun match both cups equally. Only geometry separates them.
    vectors = np.zeros((len(prompts), 768), dtype=np.float32)
    for i, prompt in enumerate(prompts):
        vectors[i, {"冰箱": 1, "遥控器": 3}.get(prompt, 0)] = 1.
    return vectors


def make_search(verify_matches=True):
    encoder = SimpleNamespace(options=SimpleNamespace(model=verify.MODEL), encode_text=Mock(side_effect=encode))
    search = LiveSearch(encoder, verify_matches=verify_matches)
    records, views = [], {}
    for gid, x, label in ((1, 2., "cup"), (2, .3, "cup"), (3, 0., "fridge")):
        box = dict(center=[x, 0., .5], size=[.1, .1, .2], yaw=0., partial=False)
        records.append(dict(id=gid, key=f"G{gid}", state="present", label=label, presence={}, box=box))
        vector = np.zeros((1, 768), dtype=np.float32)
        vector[0, 1 if gid == 3 else 0] = .18
        vector[0, 2] = np.sqrt(1 - .18**2)
        views[gid] = vector
    search.index = SearchIndex(tuple(records), views, {}, {})
    return search


class SpatialQueryTests(TestCase):
    def test_both_routes_share_one_batch_and_rank_by_distance_without_label_vectors(self):
        search = make_search()
        for handler, key in ROUTES:
            result = handler(search, {key: QUESTION, **OPTIONS})
            self.assertEqual(result["matched_ids"], [2])
            first = result["results"][0]
            self.assertEqual(first["id"], 2)
            self.assertEqual(first["anchor_ids"], [3])
            self.assertEqual(first["relation"], "nearest")
            self.assertIsNone(first.get("label_similarity"))
            self.assertIn("relation", first["adjustments"])
        search.encoder.encode_text.assert_called_once_with([QUESTION, "杯子", "冰箱"])

    def test_spatial_and_ordinary_text_caches_do_not_collide(self):
        search = make_search()
        payload = {"text": QUESTION, **OPTIONS}
        ordinary = dict(payload, use_relations=False)
        first = search_response(search, ordinary)
        self.assertEqual(first["matched_ids"], [1, 2])
        self.assertEqual(search_response(search, payload)["matched_ids"], [2])
        self.assertEqual(search_response(search, ordinary), first)
        self.assertEqual(search.encoder.encode_text.call_count, 2)

    def test_disabling_verification_keeps_original_text_and_cannot_be_overridden(self):
        for handler, key in ROUTES:
            for engine, service, request in ((True, True, False), (True, False, True), (False, True, True)):
                with self.subTest(route=key, engine=engine, service=service, request=request):
                    search = make_search(verify_matches=engine)
                    settings = SearchOptions(verify_matches=service)
                    payload = {key: QUESTION, **OPTIONS, "verify_matches": request}
                    result = handler(search, payload, settings)
                    self.assertEqual(result["matched_ids"], [1, 2])
                    self.assertNotIn("adjustments", result["results"][0])
                    search.encoder.encode_text.assert_called_once_with(QUESTION)

    def test_invalid_flags_fail_before_encoding(self):
        search = make_search()
        for handler, key in ROUTES:
            for flag in (None, "false", 0, 1):
                with self.assertRaisesRegex(ValueError, "use_relations"):
                    handler(search, {key: QUESTION, **OPTIONS, "use_relations": flag})
            for incompatible in ("use_templates", "include_absent"):
                with self.assertRaisesRegex(ValueError, "use_relations"):
                    handler(search, {key: QUESTION, **OPTIONS, incompatible: True})
        search.encoder.encode_text.assert_not_called()

    def test_ordinary_phrase_and_missing_reference_preserve_visual_search(self):
        for phrase in ("杯子", "离遥控器最近的杯子"):
            search = make_search()
            payload = {"query": phrase, **OPTIONS}
            result = vector_query_response(search, payload)
            self.assertEqual(result["matched_ids"], [1, 2])
            self.assertNotIn("relation", result["results"][0].get("adjustments", {}))
            if phrase == "杯子":
                search.encoder.encode_text.assert_called_once_with(phrase)

    def test_batch_preserves_scores_for_missing_sparse_and_low_confidence_views(self):
        from falhv2.map_maintainer.object_map.instance_mapping.semantics.spatial import _rank_three
        rng = np.random.default_rng(435)
        engine = make_search()
        items, features, conf = [], {}, {}
        for i, n in enumerate((0, 1, 2, 7, 8, 19, 64)):
            items.append(dict(engine.index.instances[0], id=i, key=f"G{i}"))
            if n:
                views = rng.normal(size=(n, 768)).astype(np.float32)
                features[i] = views / np.linalg.norm(views, axis=1, keepdims=True)
                conf[i] = rng.random(n, dtype=np.float32)
        index = SearchIndex(tuple(items), features, {}, conf)
        q = rng.normal(size=(3, 768)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        expected = [engine._rank(items, index, vector[None], True) for vector in q]
        self.assertEqual(expected, _rank_three(engine, items, index, q))

    def test_batch_uses_same_index_after_concurrent_publication(self):
        search = make_search()
        old = search.index

        def publish_during_request(text):
            search.index = SearchIndex((), {}, {}, {})
            return encode(text)

        search.encoder.encode_text.side_effect = publish_during_request
        payload = {"query": QUESTION, **OPTIONS}
        self.assertEqual(vector_query_response(search, payload)["matched_ids"], [2])
        self.assertEqual(vector_query_response(search, payload)["matched_ids"], [])
        self.assertEqual(old.instances[0]["label"], "cup")
