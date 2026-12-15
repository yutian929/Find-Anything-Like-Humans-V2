"""Offline tests for the retrieval experiment, with no model or camera required."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.debug.http import search_response
from falhv2.map_maintainer.object_map.instance_mapping.models import Box
from falhv2.map_maintainer.object_map.instance_mapping.semantics import verify
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch, SnapshotSearch
from falhv2.map_maintainer.object_map.instance_mapping.semantics.verify import (
    Intent, color_vote, parse, rerank, table_vote,
)
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot


RED, BLUE = (245, 20, 20), (20, 20, 245)


def points(color, count=100):
    return np.tile(np.uint8(color), (count, 1)), np.linspace(0, 1, count)


class VerificationTests(TestCase):
    def test_object_color_is_distinct_from_cap_and_table_colors(self):
        for text, expected in (
            ("在白色桌面上的蓝色杯子", Intent("蓝色杯子", "blue", on_table=True, table_color="white")),
            ("bottle with a red cap on the grey desk",
             Intent("bottle with a red cap", "red", cap=True, on_table=True, table_color="gray")),
            ("绿盖的瓶子", Intent("绿盖的瓶子", "green", cap=True)),
            ("黑色杯盖", Intent("黑色杯盖", "black")),
            ("box on the table", Intent("box", on_table=True)),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse(text), expected)

    def test_ambiguous_colors_and_unrelated_references_are_neutral(self):
        for text in ("白板", "红外线遥控器", "杯子旁边的红色瓶子", "不是灰色的椅子", "灰色和蓝色的罐子",
                     "red or blue ball", "a cup near a green bottle"):
            with self.subTest(text=text):
                self.assertEqual(parse(text), Intent(text))

    def test_missing_dark_and_sparse_points_cannot_disprove_a_hue(self):
        for sample in (None, points(RED, 4), points((4, 3, 2))):
            self.assertEqual(color_vote(sample, "blue"), 0)
        self.assertEqual(color_vote(points(RED), "unknown"), 0)
        rgb, z = points(BLUE)
        self.assertEqual(color_vote((rgb, z * 0), "blue", top=True), 0)
        z[:-2] = 0
        self.assertEqual(color_vote((rgb, z), "blue", top=True), 0)

    def test_shaded_white_and_upright_round_objects(self):
        shadow = points((120, 119, 122))
        self.assertEqual(color_vote(shadow, "white"), 0)
        self.assertEqual(color_vote(shadow, "white", top=True, tabletop=True), -1)
        self.assertEqual(color_vote(points(BLUE), "white"), -1)
        upright = dict(label="clock", box=dict(size=[.32, .04, .3]))
        self.assertEqual(verify.shape_vote(upright, "白色的圆形挂钟", None), 0)
        self.assertLess(verify.shape_vote(dict(upright, label="table"), "round table", None), 0)

    def test_unconfirmed_hue_cannot_earn_a_category_bonus(self):
        item = dict(id=1, label="projector", score=.099, state="present", box={})
        with patch.object(verify, "affinities", return_value={"projector": .7}):
            for samples, supported in (({}, False), ({1: points(RED)}, False), ({1: points(BLUE)}, True)):
                hit, = rerank([item.copy()], np.zeros(768), samples, parse("blue projector"))
                self.assertEqual("agreement" in hit["adjustments"], supported)
                self.assertEqual(hit["score"] > .1, supported)

    def test_cap_uses_height_even_when_body_dominates_the_sample(self):
        rgb, z = points(BLUE)
        rgb[-10:] = RED
        z[:-10] *= .5
        self.assertGreater(color_vote((rgb, z), "blue"), 0)
        self.assertLess(color_vote((rgb, z), "blue", top=True), 0)
        self.assertGreater(color_vote((rgb, z), "red", top=True), 0)

    def test_nearest_support_respects_yaw_and_ambiguous_evidence(self):
        def surface(height):
            return {"box": {"center": [0, 0, height / 2], "size": [2, .4, height], "yaw": np.pi/2}}

        target = {"box": {"center": [0, .8, 1.1], "size": [.1, .1, .2]}}
        positive = (surface(1.), 1)
        self.assertEqual(table_vote(target, [positive, (surface(.91), -1)]), 1)
        self.assertEqual(table_vote(target, [positive, (surface(.99), -1)]), 0)
        self.assertEqual(table_vote(target, [(surface(.6), -1), ({"box": {}}, 1)]), 0)
        target["box"]["center"] = [.8, 0, 1.1]
        self.assertEqual(table_vote(target, [positive]), 0)

    def test_weak_detector_label_cannot_remove_a_visual_match(self):
        rows = [dict(id=i, state="present", label=name, score=score, box={})
                for i, (name, score) in enumerate((("fork", .2), ("cup", .2), ("?", .2), ("cup", None)))]
        with patch.object(verify, "affinities", return_value={"cup": .7, "fork": .01}):
            result = rerank(rows, np.zeros(768), {}, Intent("cup"))
        self.assertEqual([r["id"] for r in result], [1, 2, 0, 3])
        strong, unknown, weak, unscored = result
        self.assertGreater(strong["score"], weak["score"])
        self.assertEqual(unknown["score"], unknown["visual_score"])
        self.assertLess(weak["score"], weak["visual_score"])
        self.assertIsNone(unscored["score"])

    def test_table_color_is_read_from_the_support_and_absent_tables_are_ignored(self):
        obj = dict(id=1, label="bottle", score=.2, state="present",
                   box={"center": [0, 0, .9], "size": [.1, .1, .2]})
        table = dict(id=2, label="desk", score=None, state="present",
                     box={"center": [0, 0, .4], "size": [1, 1, .8]})
        intent = parse("bottle on the blue desk")
        samples = {1: points(RED), 2: points(BLUE)}
        for state in ("present", "absent"):
            rows = [obj.copy(), dict(table, state=state)]
            result = rerank(rows, np.zeros(768), samples, intent, labels=False)
            self.assertNotIn("color", result[0]["adjustments"])
            if state == "present":
                self.assertGreater(result[0]["score"], obj["score"])
            else:
                self.assertEqual(result[0]["score"], obj["score"])


def vector(cosine):
    out = np.zeros(768, dtype=np.float32)
    out[:2] = cosine, np.sqrt(1 - cosine**2)
    return out


def track(gid, color):
    rgb, z = points(color, 1000)
    box = Box(np.array([gid, 0, .9]), np.array([.1, .1, .2]), 0.)
    return SimpleNamespace(global_id=gid, key=f"G{gid}", label="bottle", state="present", box=box,
                           presence={}, hits=2, last_seen_ns=10, xyz=np.column_stack((z, z, z)), colors=rgb,
                           features=[vector(.2), vector(.2)], feature_confidences=[.8, .9],
                           semantic_feature=vector(.2))


def encode(prompts):
    return np.tile(vector(1.), (1 if isinstance(prompts, str) else len(prompts), 1))


class VerifiedSearchTests(TestCase):
    def setUp(self):
        self.tracker = SimpleNamespace(tracks={1: track(1, RED), 2: track(2, BLUE)})
        self.encoder = SimpleNamespace(options=SimpleNamespace(model=Path("models") / verify.MODEL),
                                       encode_text=Mock(side_effect=encode))
        self.live = LiveSearch(self.encoder)
        self.live.publish(self.tracker, load_geometry=False)

    def save(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name)
        write_snapshot(path, self.tracker)
        (path / "summary.json").write_text(json.dumps({"textregion": {"model": verify.MODEL}}))
        return path

    def test_live_and_snapshot_agree_without_loading_geometry(self):
        saved = SnapshotSearch(self.save())
        self.assertFalse(self.live.index.geometry)
        self.assertFalse(saved.index.geometry)
        payload = {"text": "蓝色瓶子"}
        actual = search_response(self.live, payload)
        with patch.object(saved, "_encode_prompts", side_effect=encode):
            self.assertEqual(actual, search_response(saved, payload))
        self.assertEqual(actual["method"], verify.METHOD)
        self.assertEqual(actual["results"][0]["id"], 2)
        self.assertIn("color", actual["results"][0]["adjustments"])

    def test_disabled_and_legacy_search_preserve_the_original_query(self):
        path = self.save()
        plain = LiveSearch(self.encoder, verify_matches=False)
        plain.publish(self.tracker, load_geometry=False)
        saved = SnapshotSearch(path, verify_matches=False)
        doc = json.loads((path / "map.json").read_text())
        del doc["semantic_reference_sampling"]
        (path / "map.json").write_text(json.dumps(doc))
        legacy = SnapshotSearch(path)
        text = "蓝色桌子上的瓶子"
        for search in (plain, saved, legacy, self.live):
            if search is not self.live:
                self.assertFalse(search.index.samples)
            with patch.object(search, "_encode_prompts", side_effect=encode) as encode_text:
                rows = search.rank_text(text, use_templates=False, verify_matches=search is not self.live)
                encode_text.assert_called_once_with(text)
            self.assertEqual([r["id"] for r in rows], [1, 2])
            self.assertNotIn("adjustments", rows[0])

    def test_detail_model_config_bypasses_checks_before_first_detail_feature(self):
        path = self.save()
        (path / "summary.json").write_text(json.dumps({
            "textregion":{"model":verify.MODEL}, "textregion_detail":{"model":"large","enabled":True}}))
        self.assertFalse(SnapshotSearch(path).verification)
        self.encoder.detail_options = SimpleNamespace(enabled=True)
        self.assertFalse(LiveSearch(self.encoder).verification)

    def test_republish_keeps_owned_arrays_and_invalidates_changed_features(self):
        first = self.live.index
        t = self.tracker.tracks[1]
        rgb, z = first.samples[1]
        self.assertLessEqual(len(rgb), 256)
        self.assertFalse(np.shares_memory(rgb, t.colors))
        self.assertFalse(np.shares_memory(z, t.xyz))
        self.assertFalse(np.shares_memory(first.features[1], t.features[0]))
        direction = ref(t.semantic_feature)
        t.colors[:] = BLUE
        self.live.publish(self.tracker, load_geometry=False)
        second = self.live.index
        self.assertIs(second.features[1], first.features[1])
        self.assertGreater(color_vote(first.samples[1], "red"), 0)
        self.assertLess(color_vote(second.samples[1], "red"), 0)
        t.features[0] = vector(.8)
        t.semantic_feature = vector(.5)
        self.assertIsNone(direction())
        self.live.publish(self.tracker, load_geometry=False)
        self.assertIsNot(self.live.index.features[1], second.features[1])
        self.assertGreater(self.live.index.features[1][0, 0], first.features[1][0, 0])
        self.assertIs(self.live.index.features[2], first.features[2])

    def test_concurrent_queries_share_text_but_keep_their_original_snapshot(self):
        entered, release = Event(), Event()

        def pause(prompts):
            entered.set()
            self.assertTrue(release.wait(5))
            return encode(prompts)

        self.encoder.encode_text.side_effect = pause
        with ThreadPoolExecutor(max_workers=4) as pool:
            first = pool.submit(self.live.rank_text, "a blue bottle")
            try:
                self.assertTrue(entered.wait(5))
                self.tracker.tracks[1].colors[:] = BLUE
                self.tracker.tracks[2].colors[:] = RED
                self.live.publish(self.tracker, load_geometry=False)
                others = [pool.submit(self.live.rank_text, q)
                          for q in ("blue bottle", "the blue bottle", "a blue bottle")]
            finally:
                release.set()
            self.assertEqual(first.result()[0]["id"], 2)
            for task in others:
                self.assertEqual(task.result()[0]["id"], 1)
        self.encoder.encode_text.assert_called_once()


class LiveTimingTests(TestCase):
    def test_blocked_text_does_not_hold_image_session_lock(self):
        from falhv2.map_maintainer.object_map.instance_mapping.semantics.session import EncoderSession
        session = EncoderSession(None, prepare_queries=True)
        prompt_started, release = Event(), Event()
        encoder = Mock()
        def blocked(text):
            prompt_started.set()
            release.wait(5)
        encoder.encode_text.side_effect = blocked
        session._encoder = encoder
        session.warmup(np.zeros((10,10,3),np.uint8))
        encoder.prepare_tokenizer.assert_called_once()
        encoder.encode_text.assert_not_called()
        with ThreadPoolExecutor(max_workers=2) as pool:
            task = pool.submit(session.encode_text, "chair")
            try:
                self.assertTrue(prompt_started.wait(3))
                self.assertIs(pool.submit(session.encode, None, None).result(2), encoder.encode.return_value)
            finally:
                release.set()
            task.result()

    def test_optimization_preserves_all_view_scores(self):
        from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import SearchIndex, _view_score
        rng = np.random.default_rng(214)
        for n in range(1,65):
            a = rng.uniform(-1,1,n).astype(np.float32)
            conf = rng.choice(np.array([.1,.5,.9],np.float32),size=n)
            index = SearchIndex((), {}, {}, {1:conf})
            if n < 8:
                self.assertNotIn(1,index.weak_views)
            else:
                np.testing.assert_array_equal(index.weak_views[1],conf<np.median(conf))
                a[index.weak_views[1]] -= .005
            for count in (1,min(2,n)):
                expected = float(np.clip(np.partition(a,-count)[-count:].mean(),-1,1))
                self.assertEqual(_view_score(a,count),expected)

    def test_live_switch_and_api_override(self):
        from falhv2.map_maintainer.object_map.instance_mapping.debug.http import vector_query_response
        from falhv2.map_maintainer.object_map.instance_mapping.algorithm import InstanceMapAlgorithm
        from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
        from falhv2.config import load_config as system_config
        values = system_config().l3['object_map']
        cfg = load_config(values)
        self.assertTrue(InstanceMapAlgorithm(cfg).encoder.prepare_queries)
        from dataclasses import replace
        off = replace(cfg.search, verify_matches=False)
        self.assertFalse(InstanceMapAlgorithm(replace(cfg,search=off)).encoder.prepare_queries)
        source = SimpleNamespace(options=cfg.textregion,encode_text=Mock(side_effect=encode))
        live = LiveSearch(source)
        live.publish(SimpleNamespace(tracks={1:track(1,RED)}), load_geometry=False)
        payload = {'query':'白桌上的红盖水瓶','use_templates':False,'verify_matches':False}
        self.assertNotEqual(vector_query_response(live,payload)['method'], verify.METHOD)
        source.encode_text.assert_called_once_with(payload['query'])
        payload['verify_matches'] = True
        self.assertNotEqual(vector_query_response(live,payload,off)['method'], verify.METHOD)
        self.assertEqual(vector_query_response(live,payload)['method'], verify.METHOD)
        source.encode_text.assert_called_with("红盖水瓶")
        with self.assertRaises(ValueError):
            vector_query_response(live,dict(payload,verify_matches="false"))

    def test_unscored_support_is_used_without_returning_it(self):
        source = SimpleNamespace(options=SimpleNamespace(model=verify.MODEL),encode_text=Mock(side_effect=encode))
        live = LiveSearch(source)
        bottle, table = track(1,RED), track(2,BLUE)
        table.features=[]
        table.label='table'
        table.box=Box(np.array([1,0,.4]),np.array([.5,.5,.8]),0.)
        live.publish(SimpleNamespace(tracks={1:bottle,2:table}), load_geometry=False)
        text="蓝桌上的红色瓶子"
        result=live.rank_text(text)
        self.assertEqual(len(result),1)
        self.assertGreater(result[0]['adjustments']['support'],0.)
        self.assertEqual(result[0],live.rank_text(text,include_unscored=True)[0])
