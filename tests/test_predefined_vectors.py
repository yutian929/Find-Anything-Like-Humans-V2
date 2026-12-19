import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from falhv2.capabilities.vector_search.service import query_vectors
from falhv2.interfaces.search_api import _arguments
from falhv2.map_maintainer.object_map.instance_mapping.config import SearchOptions, TextRegionOptions, load_config
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics import predefined as bank
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch, query_snapshot
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot
from falhv2.config import load_config as system_config
from falhv2.register_reference import encode_pair, main as register
from test_label_vectors import track


class PredefinedTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, FALHV2_REFERENCE_DIR=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.cfg = TextRegionOptions(Path("test"))
        self.encoder = SimpleNamespace(options=self.cfg, encode_text=Mock(side_effect=AssertionError))
        self.live = LiveSearch(self.encoder)
        self.v = np.eye(3, dtype=np.float32)
        a, b, c = self.v
        tracks = {}
        for gid, views in enumerate(([a, b, c], [a, c], [a], [b], []), 1):
            item = track(gid, "bottle", gid)
            item.features = views
            item.feature_confidences = [.9] * len(views)
            tracks[gid] = item
        tracks[4].state = "absent"
        self.tracker = SimpleNamespace(tracks=tracks)
        self.live.publish(self.tracker, load_geometry=False)
        self.path = bank.save("可口可乐", [2*a, b], self.cfg, .6)

    def query(self, text="可口可乐", **kw):
        payload = _arguments("/v1/vector-search", dict(query=text, **kw))
        return vector_query_response(self.live, payload)

    def test_raw_query_and_text_fallback(self):
        with patch.object(self.live, "rank_text", return_value=[]) as text:
            for name in ["可口可乐 ", " 可口可乐", "可口可乐罐", "可口", "可口可乐\u3000"]:
                self.assertEqual(self.query(name)["query_source"], "text")
                self.assertEqual(text.call_args.args[0], name.strip())
            bank.save("Coke", self.v, self.cfg, .6)
            self.assertEqual(self.query("coke")["query_source"], "text")
            self.assertEqual(self.query("Coke")["query_source"], "predefined_visual")
            self.assertEqual(self.query()["matched_ids"], [1, 3])

    def test_threshold_no_fallback_and_top(self):
        self.assertEqual(self.query(threshold=1)["results"], [])
        self.assertEqual(self.query(top_k=1)["matched_ids"], [1])
        self.assertEqual(self.query(include_absent=True)["matched_ids"], [1, 3, 4])
        r = self.query(threshold=.49)
        self.assertEqual([row["score"] for row in r["results"]], [1, 1, .5])
        self.assertEqual((r["eligible_count"], r["scored_count"]), (4, 3))
        self.assertEqual(self.query(threshold=.5)["matched_ids"], [1, 3])
        self.encoder.encode_text.assert_not_called()

    def test_threshold_transport(self):
        with patch("falhv2.capabilities.vector_search.service.urlopen") as url:
            url.return_value.__enter__.return_value.read.return_value = b"{}"
            for override, expected in [(None, .6), (.25, .25)]:
                query_vectors({"default_threshold": .1}, "可口可乐", threshold=override)
                sent = json.loads(url.call_args.args[0].data)
                self.assertEqual(vector_query_response(self.live, sent)["threshold"], expected)
            with patch.object(self.live, "rank_text", return_value=[]):
                query_vectors({"default_threshold": .17}, "cup")
                self.assertEqual(vector_query_response(self.live, json.loads(url.call_args.args[0].data))["threshold"], .17)

    def test_snapshot(self):
        write_snapshot(self.root, self.tracker)
        (self.root / "summary.json").write_text(json.dumps({"textregion": bank.signature(self.cfg)}))
        self.assertEqual([r["id"] for r in query_snapshot(self.root, "可口可乐")], [1, 3])

    def test_validation_and_atomic_refresh(self):
        self.query()
        with self.assertRaises(FileExistsError):
            bank.save("可口可乐", self.v, self.cfg, .5)
        with self.assertRaises(ValueError):
            bank.save("可口可乐", [[0, 0]], self.cfg, .5, replace=True)
        self.assertEqual(self.query()["reference_count"], 2)
        bank.save("可口可乐", self.v, self.cfg, .5, replace=True)
        self.assertEqual(self.query()["reference_count"], 3)
        with self.assertRaises(ValueError):
            bank.lookup("可口可乐", TextRegionOptions(Path("wrong")))
        bank.save("可口可乐", [[1, 0]], self.cfg, .5, replace=True)
        with self.assertRaises(ValueError):
            self.query()
        self.path.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.query()

    def test_mask(self):
        rgb, mask = self.root / "rgb.png", self.root / "mask.png"
        Image.new("RGB", (4, 3)).save(rgb)
        for size, value in [((4, 3), 0), ((4, 3), 33), ((3, 4), 255)]:
            Image.new("L", size, value).save(mask)
            with self.assertRaises(ValueError):
                encode_pair(None, rgb, mask)
        Image.new("L", (4, 3), 255).save(mask)
        session = Mock()
        session.encode.return_value = self.v
        np.testing.assert_array_equal(encode_pair(session, rgb, mask), self.v[0])
        self.assertEqual(session.encode.call_args.args[1].shape, (1, 3, 4))

    def test_dynamic_default_and_query_priority(self):
        bank.save("茶几", self.v[:2], self.cfg)
        def run(name, default, **extra):
            return vector_query_response(self.live, dict(query=name, text_threshold=.10, **extra),
                                         SearchOptions(predefined_threshold=default, text_threshold=.15))

        for default in (1, 0, .5, -1):
            r = run("茶几", default)
            self.assertEqual((r["threshold"], r["threshold_source"]), (default, "global"))
            self.assertEqual(r["matched_ids"], [] if default == 1 else [1, 3, 2] if default < .5 else [1, 3])
            self.assertEqual(run("可口可乐", default)["threshold"], .6)
            self.assertEqual(run("可口可乐", default)["threshold_source"], "category")
            for name in ("茶几", "可口可乐"):
                once = run(name, default, threshold=0)
                self.assertEqual((once["threshold_source"], once["threshold"], once["matched_ids"]),
                                 ("query", 0, [1, 3, 2]))
        self.assertEqual(run("茶几", 1)["matched_ids"], [])
        self.assertEqual(run("可口可乐", 0)["matched_ids"], [1, 3])

    def test_config_and_invalid_thresholds(self):
        cfg = system_config(select_maps=False).l3["object_map"]
        section = cfg["semantic_search"]
        section.pop("predefined_threshold", None)
        self.assertEqual(load_config(cfg).search.predefined_threshold, SearchOptions.predefined_threshold)
        section["predefined_threshold"] = .77
        self.assertEqual(load_config(cfg).search.predefined_threshold, .77)
        for bad in (True, "0.5", -1.1, 1.1, float("nan"), float("inf"), None):
            section["predefined_threshold"] = bad
            with self.assertRaisesRegex(ValueError, "predefined_threshold"):
                load_config(cfg)
            with self.assertRaises(ValueError):
                vector_query_response(self.live, dict(query="可口可乐", threshold=bad))
            if bad is not None:
                with self.assertRaises(ValueError):
                    bank.save("bad", self.v, self.cfg, bad)

    def test_registration_without_override_and_replacement(self):
        cfg = system_config(select_maps=False)
        opts = load_config(cfg.l3["object_map"], models_dir=cfg.runtime["models_dir"]).textregion
        argv = ["--query", "杯子", "--pair", "rgb.png", "mask.png"]
        with patch("falhv2.register_reference.encode_pair", return_value=self.v[0]), patch("builtins.print"):
            register(argv)
            self.assertIsNone(bank.lookup("杯子", opts).threshold)
            register(argv + ["--replace", "--threshold", "0"])
            self.assertEqual(bank.lookup("杯子", opts).threshold, 0)
            register(argv + ["--replace"])
            self.assertIsNone(bank.lookup("杯子", opts).threshold)

    def test_snapshot_uses_visual_defaults_only(self):
        write_snapshot(self.root, self.tracker)
        (self.root / "summary.json").write_text(json.dumps({"textregion": bank.signature(self.cfg)}))
        bank.save("茶几", self.v[:2], self.cfg)
        def ids(name, **kw):
            return [r["id"] for r in query_snapshot(self.root, name, complete_search=True,
                                                     text_threshold=.1, **kw)]
        self.assertEqual(ids("茶几", predefined_threshold=1), [])
        self.assertEqual(ids("茶几", predefined_threshold=.4), [1, 3, 2])
        self.assertEqual(ids("可口可乐", predefined_threshold=.4), [1, 3])
        self.assertEqual(ids("可口可乐", predefined_threshold=.4, threshold=1), [])
        self.assertEqual(ids("茶几", predefined_threshold=1, threshold=0), [1, 3, 2])

    def test_concurrent_overrides_do_not_mutate_cached_reference(self):
        bank.save("茶几", self.v[:2], self.cfg)
        def run(i):
            payload = dict(query="茶几" if i % 2 else "可口可乐")
            if i % 3:
                payload["threshold"] = 1 if i % 3 == 1 else 0
            r = vector_query_response(self.live, payload, SearchOptions(predefined_threshold=.48))
            return r["threshold"]
        with ThreadPoolExecutor(max_workers=6) as pool:
            self.assertEqual(list(pool.map(run, range(120))), [.6, 1, 0, .48, 1, 0] * 20)

    def test_negative_ties_and_top_k_after_filter(self):
        bank.save("可口可乐", None, self.cfg, append=True, negatives=[self.v[0]])
        r = self.query(top_k=1)
        self.assertEqual(r["method"], "visual_reference_contrast")
        self.assertEqual((r["reference_count"], r["negative_count"]), (2, 1))
        self.assertEqual(r["matched_ids"], [1])
        self.assertEqual(r["threshold"], .6)
        self.assertGreater(r["results"][0]["reference_margin"], 0)
        self.assertEqual(self.query(threshold=-1)["matched_ids"], [1])
        bank.save("可口可乐", None, self.cfg, append=True, negatives=[self.v[1]])
        self.assertEqual(self.query(threshold=-1)["results"], [])
        self.encoder.encode_text.assert_not_called()
        bank.save("可口可乐", self.v[:2], self.cfg, replace=True)
        self.assertEqual(self.query()["matched_ids"], [1, 3])
        self.assertEqual(self.query()["negative_count"], 0)

    def test_negative_snapshot_and_top_k(self):
        bank.save("杯子", [self.v[1]], self.cfg, .1, negatives=[self.v[0]])
        write_snapshot(self.root, self.tracker)
        (self.root / "summary.json").write_text(json.dumps({"textregion": bank.signature(self.cfg)}))
        self.assertEqual(query_snapshot(self.root, "杯子"), [])
        rows = query_snapshot(self.root, "杯子", include_absent=True)
        self.assertEqual([r["id"] for r in rows], [4])

    def test_concurrent_appends_and_failure_atomicity(self):
        def add(i):
            bank.save("可口可乐", [self.v[i % 2]], self.cfg, append=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(add, range(18)))
        self.assertEqual(self.query()["reference_count"], 20)
        for bad in ([[1, 0]], [[0, 0, 0]], [[1, 1, float("nan")]]):
            with self.assertRaises(ValueError):
                bank.save("可口可乐", None, self.cfg, negatives=bad, append=True)
        with self.assertRaises(ValueError):
            bank.save("没有注册", self.v, self.cfg, append=True)
        self.assertEqual(self.query()["negative_count"], 0)
        self.assertEqual(self.query()["reference_count"], 20)

    def test_cli_adding_only_negatives_keeps_global_default(self):
        cfg = system_config(select_maps=False)
        opts = load_config(cfg.l3["object_map"], models_dir=cfg.runtime["models_dir"]).textregion
        with patch("falhv2.register_reference.encode_pair", side_effect=self.v), patch("builtins.print"):
            register(["--query", "杯子", "--pair", "a", "am"])
            register(["--query", "杯子", "--append", "--negative-pair", "b", "bm"])
            register(["--query", "杯子", "--append", "--pair", "c", "cm", "--threshold", "0"])
        ref = bank.lookup("杯子", opts)
        np.testing.assert_array_equal(ref.features, self.v[[0, 2]])
        np.testing.assert_array_equal(ref.negatives, self.v[[1]])
        self.assertEqual(ref.threshold, 0)
