"""Opt-in single-scale Chinese label checks, with no online model dependencies."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, load_config
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics import bilingual as bi, verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch
from test_label_vectors import track
from test_retrieval_evidence import proposal


class BilingualChecks(TestCase):
    def setUp(self):
        self.index = SimpleNamespace(feature_confidences={i: np.array([.90]) for i in range(1, 6)})
        self.q = np.eye(1, 768, dtype=np.float32)[0]

    def test_coverage(self):
        self.assertAlmostEqual(bi._coverage("会议室椅子", ("子", "椅子")), 4 / 7)
        self.assertEqual(bi._coverage("门把手", ("把手", "门把手")), 1.)
        self.assertEqual(bi._coverage("桌子", ("子", "桌面")), 0.)
        self.assertEqual(bi._coverage("红蓝绿杯", ("绿蓝红杯",)), .5)

    def test_packed_directions_and_partial_vocabulary(self):
        bank = bi._bank()
        table, directions, scale, center = bank
        self.assertEqual(len(table), 4585)
        self.assertEqual(directions.dtype, np.int8)
        idx = table["chair"][0]
        unit = directions[idx] * scale[idx]
        result = bi._compare("椅子", center + unit, {"chair", "unknown label"}, bank)
        self.assertEqual(set(result), {"chair"})
        self.assertAlmostEqual(result["chair"][0], 1., delta=.003)
        self.assertEqual(result["chair"][1], 1.)

    def test_unavailable_bank_and_ineligible(self):
        with patch.object(np, "load", side_effect=OSError), self.assertLogs(bi.__name__, level="WARNING"):
            self.assertIsNone(bi._bank.__wrapped__())
        rows = [proposal(1, "chair", .09, .45)]
        with patch.object(bi, "_bank", side_effect=AssertionError):
            for t in ("chair", " ", "汉" * 65):
                self.assertEqual(bi.adjust(deepcopy(rows), self.index, t, self.q), rows)
            for row in (dict(state="absent"), dict(label_similarity=None), dict(score=None), dict(score=.02)):
                test = [{**rows[0], **row}]
                self.assertEqual(bi.adjust(deepcopy(test), self.index, "椅子", self.q), test)
        with patch.object(bi, "_bank", return_value=None):
            self.assertEqual(bi.adjust(deepcopy(rows), self.index, "椅子", self.q), rows)
        self.index.feature_confidences.clear()
        self.assertEqual(bi.adjust(deepcopy(rows), self.index, "椅子", self.q), rows)

    def test_conflict_keeps_subtypes(self):
        rows = [proposal(1, "chair", .18, .63), proposal(2, "table", .13, .58),
                proposal(3, "office chair", .11, .58)]
        votes = {"chair": (.85, 1.), "table": (.34, 0.), "office chair": (.34, 0.)}
        with patch.object(bi, "_compare", return_value=votes):
            out = bi.adjust(rows, self.index, "椅子", self.q)
        self.assertEqual([r["id"] for r in out], [1, 3, 2])
        self.assertAlmostEqual(out[2]["score"], .05)
        self.assertAlmostEqual(out[2]["before_bilingual"], .13)
        self.assertAlmostEqual(out[1]["score"], .11)

    def test_no_stacking_or_arbitrary_tie_bias(self):
        rows = [proposal(1, "chair", .090, .46), proposal(2, "chair", .090, .46)]
        with patch.object(bi, "_compare", return_value={"chair": (.65, 0.)}):
            self.assertEqual(bi.adjust(deepcopy(rows), self.index, "座椅", self.q), rows)
            out = bi.adjust(deepcopy(rows[:1]), self.index, "座椅", self.q)
            self.assertAlmostEqual(out[0]["score"], .14)
        with patch.object(bi, "_compare", return_value={"chair": (.65, 1.)}):
            out = bi.adjust(deepcopy(rows[:1]), self.index, "座椅", self.q)
            self.assertAlmostEqual(out[0]["score"], .17)
            rows[0]["adjustments"]["fragment"] = -.05
            out = bi.adjust(rows, self.index, "座椅", self.q)
            self.assertEqual([r["id"] for r in out], [2, 1])
            self.assertAlmostEqual(out[-1]["score"], .09)

    def test_opt_in_full_set_and_cached_text(self):
        cfg = deepcopy(system_config().l3["object_map"])
        cfg["semantic_search"].pop("bilingual_check", None)
        self.assertFalse(load_config(cfg).search.bilingual_check)
        cfg["semantic_search"]["bilingual_check"] = "true"
        with self.assertRaisesRegex(ValueError, "bilingual_check"):
            load_config(cfg)
        encoder = SimpleNamespace(options=SimpleNamespace(model=verify.MODEL),
                                  encode_text=Mock(return_value=self.q[None]))
        live = LiveSearch(encoder)
        items = {i: track(i, "chair", .5) for i in (1, 2)}
        for item in items.values():
            item.features = [self.q]
            item.feature_confidences = [.85]
        live.publish(SimpleNamespace(tracks=items), load_geometry=False)
        with self.assertRaisesRegex(ValueError, "bilingual_check"):
            live.rank_text("椅子", bilingual_check=1)
        opt = SearchOptions(complete_search=True, bilingual_check=True)
        q = dict(query="椅子", export=False)
        with patch.object(bi, "adjust", wraps=bi.adjust) as check:
            vector_query_response(live, q, SearchOptions(complete_search=True))
            vector_query_response(live, dict(q, use_label_vectors=False), opt)
            check.assert_not_called()
            res = vector_query_response(live, q, opt)
            check.assert_called_once()
            self.assertEqual(res["matched_ids"], [1, 2])
            self.assertEqual(res["scored_count"], 2)
            cut = res["results"][0]["score"]
            self.assertEqual(vector_query_response(live, dict(q, threshold=cut), opt)["matched_ids"], [])
        encoder.encode_text.assert_called_once_with("椅子")

    def test_project_defaults_reach_service_cli_and_viewer(self):
        from falhv2.map_maintainer.object_map.instance_mapping import cli
        from falhv2.map_maintainer.object_map.instance_mapping.debug.search_viewer import SearchViewer

        system = system_config()
        cfg = load_config(system.l3["object_map"])
        self.assertEqual(cfg.textregion.scale, (768, 512))
        self.assertFalse(cfg.textregion_detail.enabled)
        self.assertTrue(cfg.search.complete_search and cfg.search.bilingual_check)
        self.assertIsNone(system.l4["vector-search"]["default_top_k"])
        self.assertEqual(system.l4["vector-search"]["default_threshold"], .10)

        with patch.object(cli, "query_snapshot", return_value=[]) as query, patch("builtins.print"):
            cli.main(["query", "unused", "椅子"])
        options = query.call_args.kwargs
        self.assertIsNone(options["top"])
        self.assertTrue(options["complete_search"] and options["bilingual_check"])

        viewer = SimpleNamespace(settings=cfg.search, text=SimpleNamespace(value="椅子"),
                                 templates=SimpleNamespace(value=False), search=Mock(),
                                 _run_search=lambda rank: rank())
        SearchViewer._search_text(viewer, None)
        options = viewer.search.rank_text.call_args.kwargs
        self.assertTrue(options["complete_search"] and options["bilingual_check"])
