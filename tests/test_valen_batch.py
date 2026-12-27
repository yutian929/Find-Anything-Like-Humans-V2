"""Check joint snapshot predictions and verification across all batches in a pass."""
from __future__ import annotations

import base64
from pathlib import Path
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

from falhv2.capabilities.visual_search.service import _evaluate_group, _rainbow_box
from falhv2.capabilities.visual_search.valen_client import DEFAULT_MODEL_ID, HttpValenClient, _offline_model_source


class BatchClient(HttpValenClient):
    """Record the real client questions and full BGR inputs before encoding."""

    def __init__(self):
        super().__init__("unused")
        self.batches = []

    def decisions_batch(self, jobs):
        self.batches.append(jobs)
        if jobs[0][1][0]["name"] == "present":
            return [{"present": {"probability": .1 if image[0, 0, 0] == 1 else .7},
                     "region": {"bbox": [.25, .25, .75, .75], "confidence": .02}} for image, _ in jobs]
        return [{"identity": {"probability": .6 if i == 0 else .2}} for i in range(len(jobs))]


class ValenBatchTests(unittest.TestCase):
    def test_default_4b_uses_unambiguous_offline_snapshot(self):
        self.assertEqual(DEFAULT_MODEL_ID, "Valen-Team/Valen-Decision-1.5-4B")
        self.assertEqual(HttpValenClient("unused").model, "valen-4b")
        with tempfile.TemporaryDirectory() as cache:
            repo = Path(cache) / "models--Valen-Team--Valen-Decision-1.5-4B"
            snapshot = repo / "snapshots" / "revision"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").touch()
            self.assertEqual(_offline_model_source(DEFAULT_MODEL_ID, cache), str(snapshot))
            self.assertEqual(_offline_model_source("/custom/model", cache), "/custom/model")
            (repo / "refs").mkdir()
            ref = repo / "refs" / "main"
            ref.write_text("revision")
            self.assertEqual(_offline_model_source(DEFAULT_MODEL_ID, cache), DEFAULT_MODEL_ID)
            ref.unlink()
            (snapshot.parent / "another").mkdir()
            (snapshot.parent / "another" / "config.json").touch()
            self.assertEqual(_offline_model_source(DEFAULT_MODEL_ID, cache), DEFAULT_MODEL_ID)

    def test_snapshot_cli_and_tool_only_need_a_query(self):
        from falhv2.cli import main
        from falhv2.capabilities import OPENAI_TOOL_SCHEMAS

        schema = next(s["function"]["parameters"] for s in OPENAI_TOOL_SCHEMAS
                      if s["function"]["name"] == "valen_search")
        self.assertEqual(schema["required"], ["query"])
        self.assertEqual(set(schema["properties"]), {"query", "only_views"})
        with patch("falhv2.capabilities.CapabilityRegistry") as registry, patch("falhv2.capabilities.cli._print_json"):
            self.assertEqual(main(["visual-search", "瓶装牛奶"]), 0)
            registry.return_value.valen_search.assert_called_once_with("瓶装牛奶", export=True)

    def test_rainbow_is_on_the_border_only(self):
        original = np.full((80, 120, 3), 31, np.uint8)
        for x0, y0, x1, y1 in [(10, 20, 65, 70), (0, 0, 120, 80), (119, 79, 120, 80)]:
            marked = _rainbow_box(original, [x0, y0, x1, y1])
            mask = np.zeros(original.shape[:2], np.uint8)
            cv2.rectangle(mask, (x0, y0), (x1 - 1, y1 - 1), 255, 3)
            self.assertTrue(np.all(original == 31))
            np.testing.assert_array_equal(marked[mask == 0], original[mask == 0])
            self.assertTrue(np.all(np.any(marked[mask != 0] != 31, axis=1)))
            if x1 - x0 > 1:
                self.assertGreater(len(np.unique(marked[mask != 0], axis=0)), 120)

    def test_filtered_batches_keep_snapshot_order_and_match_each_crop_to_its_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            items = []
            for index in range(5):
                path = Path(directory) / str(index)
                path.mkdir()
                self.assertTrue(cv2.imwrite(str(path / "rgb.png"), np.full((32, 48, 3), index, np.uint8)))
                items.append({
                    "pinned_dir": path,
                    "slot": "latest",
                    "view": {"station_index": index, "yaw_index": 0, "status": "fresh"},
                    "meta": {"frame_id": index, "timestamp_ns": index, "visit_id": index, "simulated": True},
                })
            client = BatchClient()
            rows = _evaluate_group(client, "蓝色杯子", items, batch_size=4)
        self.assertEqual([len(b) for b in client.batches], [4, 1, 4])
        frames = client.batches[0] + client.batches[1]
        for image, questions in frames:
            self.assertEqual(questions, [
                {"name": "present", "type": "predicate", "instructions": "图中有「蓝色杯子」。"},
                {"name": "region", "type": "bbox", "image": 0,
                 "instructions": "Locate the object described in this request: 蓝色杯子"},
            ])
        for idx, ((marked, crop), verify) in zip([0, 2, 3, 4], client.batches[2], strict=True):
            image = frames[idx][0]
            self.assertEqual([q["name"] for q in verify], ["identity"])
            self.assertIn("蓝色杯子", verify[0]["instructions"])
            np.testing.assert_array_equal(marked, _rainbow_box(image, [12, 8, 36, 24]))
            np.testing.assert_array_equal(crop, image[8:24, 12:36])
        self.assertEqual([row["station_index"] for row in rows], [0, 1, 2, 3, 4])
        self.assertEqual([row["matched"] for row in rows], [True, False, False, False, False])
        self.assertEqual([row["present"] for row in rows], [.6, None, .2, .2, .2])
        self.assertEqual([row["verification_performed"] for row in rows], [True, False, True, True, True])
        self.assertEqual(rows[1]["image_present"], .1)
        self.assertIsNone(rows[1]["bbox"])

    def test_absent_ignores_predicted_box_and_skips_verification(self):
        client = BatchClient()
        item = {"slot": "last", "view": dict(station_index=1, yaw_index=0, status="fresh"),
                "meta": dict(frame_id=1, timestamp_ns=1, visit_id=1, simulated=True)}
        with patch("falhv2.capabilities.visual_search.service._read_image", return_value=np.ones((8, 8, 3), np.uint8)):
            row, = _evaluate_group(client, "牛奶", [item], batch_size=4)
        self.assertEqual(len(client.batches), 1)
        self.assertFalse(row["matched"])
        self.assertIsNone(row["bbox_xyxy_px"])
        self.assertIsNone(row["present"])
        self.assertFalse(row["verification_performed"])

    def test_one_valid_candidate_across_batches_skips_verification(self):
        client = BatchClient()
        items = [{"slot": "last", "view": dict(station_index=i, yaw_index=0, status="fresh"),
                  "meta": dict(frame_id=i, timestamp_ns=i, visit_id=i, simulated=True)} for i in range(5)]
        valid = dict(image_present=.50001, bbox=[0, 0, 1, 1], bbox_confidence=0.)
        tie = dict(valid, image_present=.5)
        empty = dict(valid, image_present=.99, bbox=[.23, .1, .23, .9])
        absent = dict(valid, image_present=.01)
        missing = dict(valid, image_present=.99, bbox=None)
        with patch.object(client, "presence_and_locate_batch", side_effect=[[valid, tie], [empty, absent], [missing]]), patch(
            "falhv2.capabilities.visual_search.service._read_image", return_value=np.zeros((32, 48, 3), np.uint8)
        ):
            rows = _evaluate_group(client, "牛奶", items, batch_size=2)
        self.assertEqual(client.batches, [])
        self.assertEqual([row["present"] for row in rows], [.50001, None, None, None, None])
        self.assertEqual([row["matched"] for row in rows], [True, False, False, False, False])
        self.assertFalse(any(row["verification_performed"] for row in rows))
        self.assertEqual(rows[0]["bbox_xyxy_px"], [0, 0, 48, 32])
        self.assertTrue(all(row["bbox_xyxy_px"] is None for row in rows[1:]))

    def test_verify_all_cross_batch_candidates_even_for_single_item_batches(self):
        items = [{"slot": "last", "view": dict(station_index=i, yaw_index=0, status="fresh"),
                  "meta": dict(frame_id=i, timestamp_ns=i, visit_id=i, simulated=True)} for i in range(5)]
        for batch_size in (1, 2, 4):
            client = BatchClient()
            with self.subTest(batch_size=batch_size), patch(
                "falhv2.capabilities.visual_search.service._read_image", return_value=np.zeros((32, 48, 3), np.uint8)
            ):
                rows = _evaluate_group(client, "牛奶", items, batch_size=batch_size)
                reviews = [b for b in client.batches if b[0][1][0]["name"] == "identity"]
                self.assertEqual(sum(map(len, reviews)), len(items))
                self.assertTrue(all(1 <= len(b) <= batch_size for b in client.batches))
                self.assertTrue(all(row["verification_performed"] for row in rows))
                self.assertTrue(rows[-1]["matched"])

    def test_live_presence_and_location_share_one_image_and_one_request(self):
        from falhv2.capabilities.visual_search.service import evaluate_frame

        client = HttpValenClient("http://127.0.0.1:19999/v1/decisions")
        requests = []
        def respond(request, timeout):
            payload, = json.loads(request.data)["requests"]
            requests.append(payload)
            answers = [
                {"name": "region", "type": "bbox", "bbox": [.25, .25, .75, .75], "confidence": .01},
                {"name": "present", "type": "predicate", "probability": .5},
            ]
            return BytesIO(json.dumps({"responses": [{"answers": answers}]}).encode())

        image = np.full((32, 48, 3), 77, np.uint8)
        with patch("falhv2.capabilities.visual_search.valen_client.urlopen", side_effect=respond):
            row = evaluate_frame(client, "牛奶", image)
        first, = requests
        self.assertEqual(first["questions"], [
            {"name": "present", "type": "predicate", "instructions": "图中有「牛奶」。"},
            {"name": "region", "type": "bbox", "image": 0,
             "instructions": "Locate the object described in this request: 牛奶"},
        ])
        self.assertEqual(len(first["input"][0]["content"]), 1)
        self.assertEqual(row["bbox_xyxy_px"], [12, 8, 36, 24])
        self.assertEqual((row["image_present"], row["present"], row["matched"]), (.5, .5, True))

    def test_live_explicitly_empty_region_returns_a_miss_in_one_request(self):
        from falhv2.capabilities.visual_search.service import evaluate_frame

        client = HttpValenClient("http://127.0.0.1:19999/v1/decisions")
        image = np.zeros((32, 48, 3), np.uint8)
        for score, bbox in ((.1, None), (.9, None), (.9, [])):
            answers = [{"name": "present", "type": "predicate", "probability": score},
                       {"name": "region", "type": "bbox", "bbox": bbox}]
            data = {"responses": [{"answers": answers}]}
            with self.subTest(score=score, bbox=bbox), patch(
                "falhv2.capabilities.visual_search.valen_client.urlopen",
                return_value=BytesIO(json.dumps(data).encode()),
            ) as request:
                row = evaluate_frame(client, "牛奶", image)
                request.assert_called_once()
                self.assertFalse(row["matched"])
                self.assertIsNone(row["bbox_xyxy_px"])

    def test_live_combined_response_requires_both_answers(self):
        client = HttpValenClient("http://127.0.0.1:19999/v1/decisions")
        image = np.zeros((32, 48, 3), np.uint8)
        data = {"responses": [{"answers": [{"name": "present", "type": "predicate", "probability": .9}]}]}
        with patch("falhv2.capabilities.visual_search.valen_client.urlopen",
                   return_value=BytesIO(json.dumps(data).encode())):
            with self.assertRaisesRegex(ValueError, "region"):
                client.presence_and_locate(image, "牛奶")

    def test_pair_stays_in_one_message_even_on_http_batch_fallback(self):
        client = HttpValenClient("http://127.0.0.1:19999/v1/decisions")
        requests = []

        def respond(request, timeout):
            requests.append(json.loads(request.data))
            if request.full_url.endswith("/batch"):
                raise HTTPError(request.full_url, 404, "Not Found", {}, BytesIO())
            return BytesIO(json.dumps({"answers": [
                {"name": "identity", "type": "predicate", "probability": .7}
            ]}).encode())

        pairs = [(np.full((32, 48, 3), i, np.uint8), np.full((8, 12, 3), i + 10, np.uint8)) for i in (10, 90)]
        with patch("falhv2.capabilities.visual_search.valen_client.urlopen", side_effect=respond):
            self.assertEqual(client.verify_pairs_batch(pairs, "牛奶"), [.7, .7])
        self.assertEqual(requests[0]["requests"], requests[1:])
        for payload, pair in zip(requests[1:], pairs, strict=True):
            self.assertEqual(len(payload["questions"]), 1)
            message, = payload["input"]
            for part, original in zip(message["content"], pair, strict=True):
                self.assertEqual(part["type"], "input_image")
                jpg = base64.b64decode(part["image_url"].split(",", 1)[1])
                decoded = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(decoded, original)

    def test_legacy_http_server_falls_back_to_single_requests_after_404(self):
        client = HttpValenClient("http://127.0.0.1:19999/v1/decisions")
        urls = []

        def respond(request, timeout):
            urls.append(request.full_url)
            if request.full_url.endswith("/batch"):
                raise HTTPError(request.full_url, 404, "Not Found", {}, BytesIO())
            return BytesIO(json.dumps({"answers": [
                {"name": "present", "type": "predicate", "probability": 0.8}
            ]}).encode())

        questions = [{"name": "present", "type": "predicate", "instructions": "A mug is visible."}]
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with patch("falhv2.capabilities.visual_search.valen_client.urlopen", side_effect=respond):
            first = client.decisions_batch([(image, questions), (image, questions)])
            second = client.decisions_batch([(image, questions)])
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 1)
        self.assertEqual([url.endswith("/batch") for url in urls], [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
