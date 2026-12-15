"""Optional evidence ranking. Exercise controls and edge cases without model inference."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, load_config
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics import evidence, verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch
from test_label_vectors import track


def proposal(gid, name, score, affinity, **extra):
    return dict(id=gid, state="present", label=name, score=score, supported_score=.11,
                label_similarity=affinity, adjustments={}, **extra)


class EvidenceChecks(TestCase):
    def setUp(self):
        self.index = SimpleNamespace(
            features={i: np.eye(1, 768, dtype=np.float32) for i in range(1, 9)},
            feature_confidences={i: np.array([.78]) for i in range(1, 9)},
        )
        self.rows = [proposal(1, "chair", .18, .63), proposal(2, "cup", .12, .12),
                     proposal(3, "desk chair", .11, .12)]

    def test_only_cross_category_hit_is_demoted(self):
        after = evidence.adjust(self.rows, self.index)
        self.assertEqual([r["id"] for r in after], [1, 3, 2])
        self.assertAlmostEqual(after[-1]["adjustments"]["class_gap"], -.10)
        self.assertAlmostEqual(after[-1]["pre_check_score"], .12)
        self.assertAlmostEqual(after[-1]["score"], .02)

    def test_prior_context_penalty_and_missing_history(self):
        for key in ("neighbor", "context"):
            rows = deepcopy(self.rows)
            rows[1]["adjustments"][key] = -.015
            self.assertEqual(evidence.adjust(deepcopy(rows), self.index), rows)
        self.index.feature_confidences.clear()
        self.assertEqual(evidence.adjust(deepcopy(self.rows), self.index), self.rows)

    def test_unknown_no_bank_and_excluded_rows(self):
        with patch.object(verify, "_bank", return_value=None):
            self.assertEqual(evidence.adjust(deepcopy(self.rows), self.index), self.rows)
        self.rows[0]["state"] = "absent"
        self.rows[-1]["score"] = None
        self.rows[1]["label_similarity"] = None
        self.assertEqual(evidence.adjust(deepcopy(self.rows), self.index), self.rows)
        self.assertEqual(evidence.adjust([], self.index), [])

    def test_agreement_with_detector_or_visual_word_is_bounded(self):
        rows = [proposal(1, "chair", .095, .69), proposal(2, "cup", .095, .38,
                                                         visual_word="mug", word_similarity=.61)]
        new = evidence.adjust(rows, self.index)
        self.assertEqual([r["id"] for r in new], [2, 1])
        self.assertAlmostEqual(new[0]["score"], .125)
        self.assertAlmostEqual(new[1]["score"], .120)

    def test_weak_isolated_word_is_discounted_once(self):
        items = [proposal(i, "cup", .14, .1, visual_word="mug", word_similarity=.6) for i in (1, 2, 3)]
        with patch.object(evidence, "word_lookup", return_value=lambda name: np.zeros(768)), \
             patch.object(verify, "_bank", return_value=({}, None, None, np.zeros(768))):
            self.assertAlmostEqual(evidence.adjust(deepcopy(items[:1]), self.index)[0]["score"], .09)
            self.assertEqual(evidence.adjust(deepcopy(items), self.index), items)

    def test_config_and_http_opt_in_no_extra_query_encoding(self):
        cfg = system_config().l3["object_map"]
        cfg["semantic_search"].pop("evidence_check", None)
        self.assertFalse(load_config(cfg).search.evidence_check)
        cfg["semantic_search"]["evidence_check"] = 1
        with self.assertRaisesRegex(ValueError, "evidence_check"):
            load_config(cfg)
        feature = self.index.features[1]
        encoder = SimpleNamespace(options=SimpleNamespace(model=verify.MODEL), encode_text=Mock(return_value=feature))
        live = LiveSearch(encoder)
        item = track(1, "chair", .5)
        item.features = [feature[0]]
        item.feature_confidences = [.78]
        live.publish(SimpleNamespace(tracks={1: item}), load_geometry=False)
        with self.assertRaisesRegex(ValueError, "evidence_check"):
            live.rank_text("chair", evidence_check=1)
        q = dict(query="chair", export=False)
        opt = SearchOptions(complete_search=True, evidence_check=True)
        with patch.object(evidence, "adjust", wraps=evidence.adjust) as check:
            vector_query_response(live, q, SearchOptions(complete_search=True))
            vector_query_response(live, dict(q, complete_search=False, general_search=True, use_templates=False), opt)
            with patch.object(verify, "_bank", side_effect=AssertionError):
                vector_query_response(live, dict(q, use_label_vectors=False), opt)
            check.assert_not_called()
            ids = vector_query_response(live, q, opt)["matched_ids"]
            self.assertEqual(ids, [1])
            check.assert_called_once()
            score = live.rank_text("chair", complete_search=True, evidence_check=True)[0]["score"]
            self.assertEqual(vector_query_response(live, dict(q, threshold=score), opt)["matched_ids"], [])
        encoder.encode_text.assert_called_once_with("chair")
