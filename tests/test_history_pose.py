"""Exposure-time mapping and independent live TF for the integrated L2."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgpack
import numpy as np

from falhv2.config import load_config
from falhv2.robot_adapter.adapters.realman import RealManAdapter
from falhv2.robot_adapter.telemetry import AdapterTelemetry


class HistoryPoseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(robot_override="jicheng", select_maps=False)
        self.adapter = RealManAdapter(self.cfg.adapter_config())
        self.adapter._bridge = SimpleNamespace(check=lambda: None)
        self.tap = self.adapter._receiver = AdapterTelemetry("inproc://history-test")
        self.now = time.time_ns()
        self.tap._ingest([b"rgbd.pose", msgpack.packb(dict(
            type="rgbd_pose", timestamp_ns=self.now - 2_200_000_000,
            T_map_base=np.eye(4).tolist(), camera_frame="optical",
        ))])

    def feed_tf(self, age_ms):
        base = np.eye(4)
        base[0, 3] = 7.
        self.tap._ingest([b"tf.live", msgpack.packb(dict(
            type="live_tf", timestamp_ns=self.now - age_ms * 1_000_000,
            frame_id="map", base_frame="base_footprint", T_map_base=base.tolist(),
            camera_frame="optical", mount_timestamp_ns=self.now - 900_000_000,
        ))])

    def test_history_only_on_integrated_profile(self):
        self.assertEqual(self.cfg.l2["max_frame_age_ms"], 2500)
        ros = self.cfg.adapter_config()["ros2"]
        self.assertEqual(ros["max_frame_age_ms"], 2500)
        self.assertEqual(ros["odom_history_s"], 5)
        self.assertEqual((ros["sync_slop_ms"], ros["odom_slop_ms"]), (15, 100))
        old = load_config(robot_override="realman", select_maps=False)
        self.assertEqual(old.l2["max_frame_age_ms"], 500)
        self.assertFalse(old.adapter_config()["ros2"].get("live_tf_pose"))

    def test_history_never_supplies_navigation_pose(self):
        with patch("time.time_ns", return_value=self.now):
            self.assertTrue(self.adapter.check_health()["rgbd_ready"])
            with self.assertRaises(RuntimeError):
                self.adapter.get_pose()
            for age in (501, -101):
                self.feed_tf(age)
                with self.assertRaises(RuntimeError):
                    self.adapter.get_pose()
            self.feed_tf(30)
            pose = self.adapter.get_pose()
            self.assertEqual((pose["x"], pose["timestamp_ns"]), (7., self.now - 30_000_000))
            self.assertEqual(self.tap.latest_frame_meta["T_map_base"][0][3], 0.)
            with self.assertRaisesRegex(RuntimeError, "stale"):
                self.adapter.get_camera_calibration()
            self.tap.latest_frame_meta = None
            self.assertEqual(self.adapter.get_pose()["x"], 7.)
