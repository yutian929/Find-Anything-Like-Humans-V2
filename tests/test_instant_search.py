"""Current RGB-D searches must never touch snapshot.db or switch to replay data."""
import base64
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import zmq

from falhv2.capabilities.registry import OPENAI_TOOL_SCHEMAS, CapabilityRegistry
from falhv2.capabilities.visual_search.service import _rainbow_box
from falhv2.cli import main
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.models import CameraIntrinsics, RGBDFrame
from falhv2.robot_adapter.stream import latest_rgbd_pose


def exposure():
    pose = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]], float)
    return RGBDFrame(17, time_ns(), np.full((20, 20, 3), [3, 5, 7], dtype=np.uint8),
                     np.full((20, 20), 2, dtype=np.float32),
                     CameraIntrinsics(20, 20, 10, 20, 8, 7), pose, map_id="room")


class InstantSearchTests(unittest.TestCase):
    def setUp(self):
        self.registry = CapabilityRegistry()
        self.client = Mock(spec=["presence_and_locate", "verify_pairs_batch"])
        self.client.presence_and_locate.return_value = dict(
            image_present=.54, bbox=[.25, .25, .75, .75], bbox_confidence=.02)
        self.client.verify_pairs_batch.side_effect = AssertionError("Live search must not request verification")
        self.frame = exposure()

    def search(self, **options):
        with patch("falhv2.robot_adapter.stream.latest_rgbd_pose", return_value=self.frame) as capture, \
                patch.object(SnapshotMapStore, "pin_snapshots_for_search", side_effect=AssertionError):
            result = self.registry.instant_search(" 蓝杯 ", valen_client_override=self.client,
                                                  export=options.pop("export", False), **options)
        capture.assert_called_once()
        return result

    def assert_png(self, encoded, expected_bgr):
        png = base64.b64decode(encoded, validate=True)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        pixels = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(pixels, expected_bgr)

    def assert_images(self, result, marked=None):
        self.assertEqual(result["image_type"], "rgb")
        self.assert_png(result["image_base64"], self.frame.rgb[:, :, ::-1])
        if marked is None:
            self.assertIsNone(result["bbox_base64"])
        else:
            self.assert_png(result["bbox_base64"], marked)

    def test_projection_and_vector_layout(self):
        result = self.search()
        self.assertEqual(set(result), {"status", "success", "method", "query_source", "threshold", "eligible_count",
                                       "scored_count", "matched_ids", "results", "image_type", "image_base64",
                                       "bbox_base64"})
        self.assertIs(result["success"], True)
        self.assertEqual(result["matched_ids"], [-1])
        row, = result["results"]
        self.assertEqual(set(row), {"key", "id", "state", "label", "box", "presence", "score", "raw_score"})
        self.assertEqual(row["presence"]["frame_id"], 17)
        self.assertEqual(row["presence"]["bbox_xyxy_px"], [5, 5, 15, 15])
        self.assertEqual(row["box"], {"center": [.8, 2.2, 5.0], "size": None, "yaw": None, "partial": True})
        self.assertEqual(row["presence"]["image_present"], .54)
        self.assertEqual(row["presence"]["bbox_confidence"], .02)
        self.assertEqual(row["presence"]["evidence"], "valen_frame")
        self.assertEqual(row["presence"]["present"], .54)
        self.assertEqual((row["score"], row["raw_score"], result["threshold"]), (.54, .54, .5))
        self.client.presence_and_locate.assert_called_once()
        self.client.verify_pairs_batch.assert_not_called()
        image, target = self.client.presence_and_locate.call_args.args
        self.assertEqual(target, "蓝杯")
        np.testing.assert_array_equal(image, self.frame.rgb[:, :, ::-1])
        self.assert_images(result, _rainbow_box(image, [5, 5, 15, 15]))
        json.dumps(result, allow_nan=False)

    def test_no_fabricated_depth(self):
        for value in (0, np.nan):
            self.frame.depth_m.fill(value)
            result = self.search()
            self.assertIs(result["success"], True)
            self.assert_images(result, _rainbow_box(self.frame.rgb[:, :, ::-1], [5, 5, 15, 15]))
            row, = result["results"]
            self.assertIsNone(row["box"]["center"])
            self.assertFalse(row["presence"]["localized"])
        self.frame.depth_m.fill(1)
        self.frame.depth_m[:, 10:] = 3
        self.assertIsNone(self.search()["results"][0]["box"]["center"])

    def test_absent_ignores_proposed_box_and_skips_verification(self):
        self.client.presence_and_locate.return_value["image_present"] = .499
        result = self.search()
        self.assertIs(result["success"], False)
        self.assertEqual(result["results"], [])
        self.assert_images(result)
        self.client.presence_and_locate.assert_called_once()
        self.client.verify_pairs_batch.assert_not_called()

    def test_default_is_accurate_and_fast_never_falls_back(self):
        self.assertEqual(self.search(), self.search(mode="accurate"))
        with patch("falhv2.capabilities.instant_search.query_frame", side_effect=ConnectionError) as fast, \
                patch.object(self.registry, "_get_valen_client", side_effect=AssertionError):
            with self.assertRaises(ConnectionError):
                self.search(mode="fast")
            fast.assert_called_once()
            self.registry.replaying = True
            replay = self.registry.instant_search("杯子", mode="fast")
            self.assertEqual(replay["status"], "replay_unavailable")
            self.assertIs(replay["success"], False)
            self.assertNotIn("image_base64", replay)
            self.assertNotIn("bbox_base64", replay)
            fast.assert_called_once()
        for kwargs in ({"mode": "parallel"}, {"threshold": .1}, {"mode": "fast", "threshold": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.registry.instant_search("杯子", **kwargs)

    def test_busy_fast_frame_and_cli_errors_are_unsuccessful(self):
        with patch("falhv2.capabilities.instant_search.query_frame", return_value={"status": "busy", "error": "busy"}):
            busy = self.search(mode="fast")
            self.assertEqual(busy["status"], "busy")
            self.assertIs(busy["success"], False)
            self.assertNotIn("image_base64", busy)
            self.assertNotIn("bbox_base64", busy)
        for args in (["instant-search", "杯子", "--threshold", ".1"],
                     ["vector-search", "杯子", "--top-k", "0"], ["visual-search", " "]):
            with self.subTest(args=args), redirect_stdout(StringIO()) as out:
                self.assertEqual(main([*args, "--no-export"]), 1)
                error = json.loads(out.getvalue())
                self.assertIs(error["success"], False)
                self.assertTrue(error["error"])

    def test_fast_cli_and_export(self):
        answer = {"eligible_count": 2, "scored_count": 2,
                  "match": {"bbox_xyxy_px": [5, 5, 15, 15], "bbox_confidence": .65, "score": .23}}
        with TemporaryDirectory() as tmp, patch("falhv2.capabilities.instant_search.query_frame", return_value=answer):
            self.registry.outputs_dir = Path(tmp)
            hit = self.search(mode="fast", export=True)
            self.assertIs(hit["success"], True)
            self.assertEqual(hit["method"], "siglip2_instant")
            self.assert_images(hit, _rainbow_box(self.frame.rgb[:, :, ::-1], [5, 5, 15, 15]))
            self.assertEqual(hit["results"][0]["box"]["center"], [.8, 2.2, 5.0])
            evidence = hit["results"][0]["evidence"]
            self.assertEqual(Path(evidence["bbox_path"]).read_bytes(), base64.b64decode(hit["bbox_base64"]))
            self.assertEqual(evidence["frame_id"], self.frame.frame_id)
            np.testing.assert_array_equal(cv2.imread(evidence["crop_path"]), self.frame.rgb[5:15, 5:15, ::-1])
            self.assertEqual(json.loads(Path(hit["result_json_path"]).read_text()), hit)
            with patch("falhv2.robot_adapter.stream.latest_rgbd_pose", return_value=self.frame), redirect_stdout(StringIO()) as out:
                self.assertEqual(main(["instant-search", "杯子", "--mode", "fast", "--threshold", ".24", "--no-export"]), 0)
            miss = json.loads(out.getvalue())
            self.assertIs(miss["success"], False)
            self.assertEqual(miss["results"], [])
            self.assert_images(miss)
            self.assertEqual(miss["image_base64"], hit["image_base64"])

    def test_missing_or_empty_box_is_a_miss_before_pixel_rounding(self):
        for box in (None, [], [.27, .25, .27, .75], [.25, .43, .75, .43]):
            with self.subTest(box=box):
                self.client.presence_and_locate.return_value["bbox"] = box
                result = self.search()
                self.assertIs(result["success"], False)
                self.assertEqual((result["scored_count"], result["matched_ids"], result["results"]), (0, [], []))
                self.assert_images(result)
        self.client.verify_pairs_batch.assert_not_called()

    def test_presence_tie_and_valid_box_hit_even_at_zero_box_confidence(self):
        self.client.presence_and_locate.return_value.update(image_present=.5, bbox_confidence=0.)
        result = self.search()
        self.assertEqual(result["matched_ids"], [-1])
        self.assertEqual(result["results"][0]["score"], .5)
        self.client.presence_and_locate.assert_called_once()
        self.client.verify_pairs_batch.assert_not_called()

    def test_export_is_opt_in_for_the_caller(self):
        with TemporaryDirectory() as tmp:
            self.registry.outputs_dir = Path(tmp)
            self.search()
            self.assertEqual(list(Path(tmp).iterdir()), [])
            result = self.search(export=True)
            report = Path(result["result_json_path"])
            self.assertEqual(report.parent.parent.name, "instant")
            self.assertEqual(json.loads(report.read_text()), result)
            evidence = result["results"][0]["evidence"]
            self.assertEqual(evidence["source"], "live_frame")
            image = self.frame.rgb[:, :, ::-1]
            np.testing.assert_array_equal(cv2.imread(evidence["bbox_path"]), _rainbow_box(image, [5, 5, 15, 15]))
            np.testing.assert_array_equal(cv2.imread(evidence["crop_path"]), image[5:15, 5:15])
            self.client.verify_pairs_batch.assert_not_called()
            sizes = sum(Path(evidence[key]).stat().st_size for key in ("rgb_path", "bbox_path", "crop_path"))
            self.assertEqual(result["export"]["image_bytes"], sizes)

    def test_miss_exports_only_the_report(self):
        self.client.presence_and_locate.return_value["image_present"] = .1
        self.frame.rgb[:] = np.arange(self.frame.rgb.size, dtype=np.uint8).reshape(self.frame.rgb.shape)
        original = self.frame.rgb.copy()
        with TemporaryDirectory() as tmp:
            self.registry.outputs_dir = Path(tmp)
            result = self.search(export=True)
            report = Path(result["result_json_path"])
            self.assertEqual(list(report.parent.iterdir()), [report])
            self.assertIs(result["success"], False)
            self.assert_images(result)
            np.testing.assert_array_equal(self.frame.rgb, original)
            self.assertEqual(json.loads(report.read_text()), result)
            self.assertEqual(result["export"]["image_bytes"], 0)

    def test_inline_images_survive_failed_export(self):
        with TemporaryDirectory() as tmp:
            self.registry.outputs_dir = Path(tmp)
            with patch("falhv2.search_artifacts.create_result_dir", side_effect=OSError("no space")), \
                    self.assertLogs("falhv2.search_artifacts", level="WARNING"):
                result = self.search(export=True)
        self.assertIn("export_error", result)
        self.assertIs(result["success"], True)
        self.assert_images(result, _rainbow_box(self.frame.rgb[:, :, ::-1], [5, 5, 15, 15]))

    def test_l2_subscription_and_replay_isolation(self):
        with TemporaryDirectory() as tmp:
            self.registry.system_config.l2["stream_endpoint"] = f"ipc://{tmp}/rgbd.ipc"
            adapter = MockRobotAdapter(self.registry.system_config.l2)
            adapter.start()
            try:
                result = self.registry.instant_search("cup", valen_client_override=self.client, export=False)
                self.assertEqual(result["results"][0]["presence"]["map_id"], "mock")
            finally:
                adapter.stop()
            self.client.reset_mock()
            result = self.registry.instant_search("cup", valen_client_override=self.client, frame_timeout_s=.02)
            self.assertEqual(result["status"], "frame_unavailable")
            self.assertIs(result["success"], False)
            self.assertNotIn("image_base64", result)
            self.assertNotIn("bbox_base64", result)
            self.assertNotIn("image_type", result)
            self.client.presence_and_locate.assert_not_called()
            self.registry.replaying = True
            with patch("falhv2.robot_adapter.stream.latest_rgbd_pose") as capture:
                self.assertEqual(self.registry.instant_search("cup")["status"], "replay_unavailable")
            capture.assert_not_called()

    def test_stale_future_and_out_of_order_frames(self):
        now = time_ns()
        frames = [exposure() for _ in range(4)]
        from dataclasses import replace
        frames = [replace(f, frame_id=i, timestamp_ns=now + dt)
                  for i, (f, dt) in enumerate(zip(frames, [-900_000_000, 600_000_000, -1, -80_000_000]))]
        with patch("falhv2.robot_adapter.stream.zmq.Context.instance") as context, \
                patch("falhv2.robot_adapter.stream.decode_rgbd_pose", side_effect=frames):
            socket = context.return_value.socket.return_value.__enter__.return_value
            socket.poll.return_value = True
            self.assertEqual(latest_rgbd_pose(self.registry.system_config.l2).frame_id, 2)
            socket.setsockopt.assert_any_call(zmq.SUBSCRIBE, b"rgbd.pose")

    def test_retired_thresholds_are_not_cli_or_agent_arguments(self):
        params = next(s["function"]["parameters"] for s in OPENAI_TOOL_SCHEMAS
                      if s["function"]["name"] == "instant_search")
        self.assertEqual(set(params["properties"]), {"query", "frame_timeout_s", "export", "expected_xyz"})
        self.assertEqual(params["required"], ["query"])
        for flag in ("--predicate-min", "--bbox-min"):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                main(["instant-search", "杯子", flag, "0.65"])
            self.assertEqual(exc.exception.code, 2)

    def test_cli_and_registered_call(self):
        with patch("falhv2.capabilities.registry.build_valen_client", return_value=self.client), \
                patch("falhv2.robot_adapter.stream.latest_rgbd_pose", return_value=self.frame) as capture:
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["instant-search", "杯子", "--frame-timeout-s", "1", "--no-export"]), 0)
            self.assertEqual(capture.call_args.kwargs["timeout_s"], 1)
            result = self.registry.dispatch_tool("instant_search", {"query": "杯子", "export": False})
            self.assertIs(result["success"], True)
            self.assertEqual(json.loads(out.getvalue()), result)
            capture.side_effect = TimeoutError("no frame")
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["instant-search", "-q", "杯子", "--no-export"]), 1)
            unavailable = json.loads(out.getvalue())
            self.assertEqual(unavailable["status"], "frame_unavailable")
            self.assertIs(unavailable["success"], False)
