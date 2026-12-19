"""Deterministic bridge scheduling checks. No ROS graph or sockets required."""
from collections import Counter, deque
from concurrent.futures import Future
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

try:
    from falhv2.robot_adapter.ros2.rgbd_slam_node import L2RgbdSlamBridge, PendingFrame
except ModuleNotFoundError as exc:
    if exc.name not in {"rclpy", "message_filters", "tf2_ros", "nav_msgs", "sensor_msgs"}:
        raise
    raise unittest.SkipTest("Source the ROS environment for bridge scheduling tests") from exc


class LatencyTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time_ns()
        self.node = SimpleNamespace(
            options=SimpleNamespace(tf_timeout_ms=150, max_frame_age_ms=500,
                                    odom_slop_ms=100, target_frame="map", base_frame="base"),
            stats=Counter(), decoder=Mock(), inflight=None, pending=deque(maxlen=8),
            tf_buffer=Mock(), odom_samples=[(self.now, 0., 0.)], decode=Mock(),
            color_info=None, depth_info=None, publish_rgbd=Mock(), discard_invalid=Mock(),
        )

    def pair(self, age_ms):
        image = SimpleNamespace(header=SimpleNamespace(frame_id="optical"))
        stamp = SimpleNamespace(nanoseconds=self.now - age_ms * 1_000_000)
        return PendingFrame(image, image, stamp, stamp.nanoseconds, time.monotonic())

    def test_history_uses_seconds_even_at_high_odom_rates(self):
        from nav_msgs.msg import Odometry
        n = self.node
        n.odom_samples = deque()
        n.odom_history_ns = 5_000_000_000
        n.options.max_future_ms = 100
        msg = Odometry()
        with patch("time.time_ns", return_value=self.now):
            for ms in range(5100, -1, -5):
                stamp = self.now - ms * 1_000_000
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
                L2RgbdSlamBridge.on_odom(n, msg)
        self.assertEqual(len(n.odom_samples), 1001)
        self.assertEqual(n.odom_samples[0][0], self.now - n.odom_history_ns)

    def test_busy_decoder_does_not_queue_and_next_lookup_selects_newest(self):
        n = self.node
        first, second, third = self.pair(30), self.pair(20), self.pair(10)
        future = Future()
        n.decoder.submit.side_effect = [future, Future()]
        n.pending.append(first)
        L2RgbdSlamBridge.flush_pending(n)
        n.pending.extend([second, third])
        L2RgbdSlamBridge.flush_pending(n)
        self.assertEqual(n.decoder.submit.call_count, 1)
        n.publish_rgbd.assert_not_called()
        future.set_result("images")
        L2RgbdSlamBridge.flush_pending(n)
        self.assertIs(n.publish_rgbd.call_args.args[0], first)
        self.assertIs(n.decoder.submit.call_args.args[1], third)
        self.assertEqual(n.stats["superseded"], 1)
        self.assertFalse(n.pending)

    def test_deadlines_are_counted_separately(self):
        n = self.node
        n.pending.append(self.pair(250))
        with patch("time.monotonic", return_value=n.pending[0].queued_at + .2):
            L2RgbdSlamBridge.flush_pending(n)
        n.pending.append(self.pair(550))
        L2RgbdSlamBridge.flush_pending(n)
        self.assertEqual(n.stats, Counter(expired=2, wait_timeout=1, aged_in_queue=1))
        n.decoder.submit.assert_not_called()

    def test_late_decoder_result_is_dropped_before_send(self):
        n = self.node
        n.publisher = Mock()
        n.rgbd_topic = b"rgbd.pose"
        n.options.depth_scale_m = .001
        n.latest_grid_data = SimpleNamespace(map_id="map")
        from geometry_msgs.msg import Transform
        tf = Transform()
        tf.rotation.w = 1.
        images = (b"", b"", {"width": 640, "height": 480})
        L2RgbdSlamBridge.publish_rgbd(n, self.pair(501), tf, tf, n.odom_samples[0], images)
        n.publisher.send_multipart.assert_not_called()
        self.assertEqual(n.stats, Counter(expired=1, aged_in_decode=1))
