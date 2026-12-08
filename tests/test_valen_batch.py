"""Batching keeps independent snapshot answers and two-stage verification aligned."""
from __future__ import annotations

from pathlib import Path
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

from falhv2.capabilities.visual_search.service import _evaluate_group
from falhv2.capabilities.visual_search.valen_client import HttpValenClient


class BatchClient:
    def __init__(self):
        self.inspect_sizes = []
        self.verify_sizes = []

    def inspect_batch(self, images, target):
        self.inspect_sizes.append(len(images))
        return [dict(present=0.9, visibility=float(index), bbox=[0.1, 0.1, 0.9, 0.9],
                     bbox_confidence=0.8) for index, _ in enumerate(images)]

    def verify_batch(self, crops, target):
        self.verify_sizes.append(len(crops))
        return ["match" if index == 0 else "other" for index, _ in enumerate(crops)]


class ValenBatchTests(unittest.TestCase):
    def test_independent_images_keep_snapshot_order_and_crop_results(self):
        with tempfile.TemporaryDirectory() as directory:
            items = []
            for index in range(5):
                path = Path(directory) / str(index)
                path.mkdir()
                self.assertTrue(cv2.imwrite(str(path / "rgb.png"), np.zeros((32, 32, 3), dtype=np.uint8)))
                items.append({
                    "pinned_dir": path,
                    "slot": "latest",
                    "view": {"station_index": index, "yaw_index": 0, "status": "fresh"},
                    "meta": {"frame_id": index, "timestamp_ns": index, "visit_id": index, "simulated": True},
                })
            client = BatchClient()
            rows = _evaluate_group(client, "blue mug", items, 0.65, 0.5, batch_size=4)
        self.assertEqual(client.inspect_sizes, [4, 1])
        self.assertEqual(client.verify_sizes, [4, 1])
        self.assertEqual([row["station_index"] for row in rows], [0, 1, 2, 3, 4])
        self.assertEqual([row["crop_choice"] for row in rows], ["match", "other", "other", "other", "match"])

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
