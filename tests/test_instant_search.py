"""Current RGB-D searches must never touch snapshot.db or switch to replay data."""
from contextlib import redirect_stdout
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

from falhv2.capabilities.registry import CapabilityRegistry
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
        self.client = Mock()
        self.client.inspect.return_value = dict(present=.9, visibility=2, bbox=[.25, .25, .75, .75],
                                                bbox_confidence=.8)
        self.client.verify.return_value = "match"
        self.frame = exposure()

    def search(self, **options):
        with patch("falhv2.robot_adapter.stream.latest_rgbd_pose", return_value=self.frame) as capture, \
                patch.object(SnapshotMapStore, "pin_snapshots_for_search", side_effect=AssertionError):
            result = self.registry.instant_search(" 蓝杯 ", valen_client_override=self.client,
                                                  export=options.pop("export", False), **options)
        capture.assert_called_once()
        return result

    def test_projection_and_vector_layout(self):
        result = self.search()
        self.assertEqual(set(result), {"status", "method", "query_source", "threshold", "eligible_count",
                                       "scored_count", "matched_ids", "results"})
        self.assertEqual(result["matched_ids"], [-1])
        row, = result["results"]
        self.assertEqual(set(row), {"key", "id", "state", "label", "box", "presence", "score", "raw_score"})
        self.assertEqual(row["presence"]["frame_id"], 17)
        self.assertEqual(row["presence"]["bbox_xyxy_px"], [5, 5, 15, 15])
        self.assertEqual(row["box"], {"center": [.8, 2.2, 5.0], "size": None, "yaw": None, "partial": True})
        self.assertEqual(row["score"], .9)
        self.assertEqual(self.client.inspect.call_args.args[0][0, 0].tolist(), [7, 5, 3])
        self.assertEqual(self.client.verify.call_args.args[0].shape, (10, 10, 3))
        self.assertEqual(self.client.verify.call_args.args[1], "蓝杯")
        json.dumps(result, allow_nan=False)

    def test_no_fabricated_depth(self):
        for value in (0, np.nan):
            self.frame.depth_m.fill(value)
            row, = self.search()["results"]
            self.assertIsNone(row["box"]["center"])
            self.assertFalse(row["presence"]["localized"])
        self.frame.depth_m.fill(1)
        self.frame.depth_m[:, 10:] = 3
        self.assertIsNone(self.search()["results"][0]["box"]["center"])

    def test_miss_threshold_or_negative_crop(self):
        self.assertEqual(self.search(predicate_min=.91)["results"], [])
        self.assertEqual(self.search(bbox_min=.81)["matched_ids"], [])
        self.client.verify.assert_not_called()
        self.client.verify.return_value = "uncertain"
        self.assertEqual(self.search()["scored_count"], 0)
        self.client.verify.assert_called_once()
        with self.assertRaises(ValueError):
            self.search(bbox_min=float("nan"))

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
            self.assertIsNotNone(cv2.imread(evidence["bbox_path"]))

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
            self.client.inspect.assert_not_called()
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

    def test_cli_and_registered_call(self):
        with patch("falhv2.capabilities.registry.build_valen_client", return_value=self.client), \
                patch("falhv2.robot_adapter.stream.latest_rgbd_pose", return_value=self.frame) as capture:
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["instant-search", "杯子", "--frame-timeout-s", "1", "--no-export"]), 0)
            self.assertEqual(capture.call_args.kwargs["timeout_s"], 1)
            result = self.registry.dispatch_tool("instant_search", {"query": "杯子", "export": False})
            self.assertEqual(json.loads(out.getvalue()), result)
            capture.side_effect = TimeoutError("no frame")
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["instant-search", "-q", "杯子", "--no-export"]), 1)
            self.assertEqual(json.loads(out.getvalue())["status"], "frame_unavailable")
