"""L2 clock alignment, freshness, and upper-layer boundary checks."""

import time
import unittest
from types import SimpleNamespace
import msgpack

from falhv2.capabilities.navigation.service import get_robot_pose, navigate_to
from falhv2.robot_adapter.adapters.realman import RealManAdapter
from falhv2.robot_adapter.telemetry import AdapterTelemetry
from falhv2.robot_adapter.timing import closest_odom, validate_rgbd_timing


class L2TimeBoundaryTests(unittest.TestCase):
    def test_rgbd_clock_and_pair_alignment(self):
        now = 1_000_000_000
        limits = dict(max_pair_skew_ns=15_000_000, max_age_ns=500_000_000,
                      max_future_ns=100_000_000)
        validate_rgbd_timing(now - 100_000_000, now - 110_000_000, now, **limits)
        with self.assertRaisesRegex(ValueError, "not aligned"):
            validate_rgbd_timing(now, now - 20_000_000, now, **limits)
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_rgbd_timing(now - 600_000_000, now - 600_000_000, now, **limits)
        with self.assertRaisesRegex(ValueError, "future"):
            validate_rgbd_timing(now + 200_000_000, now + 200_000_000, now, **limits)

    def test_odom_must_align_with_frame(self):
        samples = [(1_000_000_000, 0.1, 0.2), (1_100_000_000, 0.3, 0.4)]
        self.assertEqual(closest_odom(samples, 1_080_000_000, max_skew_ns=30_000_000), samples[1])
        self.assertIsNone(closest_odom(samples, 1_080_000_000, max_skew_ns=10_000_000))

    def test_grid_heartbeat_does_not_refresh_source(self):
        receiver = AdapterTelemetry("ipc:///tmp/unused-l2-test.ipc")
        def payload(source_ns):
            return [b"slam.grid", msgpack.packb(
                {"type": "slam_grid", "map_id": "lab", "source_received_at_ns": source_ns},
                use_bin_type=True)]
        first_source = time.time_ns()
        receiver._ingest(payload(first_source))
        first = receiver.latest_grid_mono
        receiver._ingest(payload(first_source))
        self.assertEqual(receiver.latest_grid_mono, first)
        receiver._ingest(payload(time.time_ns()))
        self.assertGreaterEqual(receiver.latest_grid_mono, first)
        receiver._ingest(payload(time.time_ns() - 60_000_000_000))
        self.assertGreater(time.monotonic() - receiver.latest_grid_mono, 30.0)

    def test_realman_rejects_stale_cached_data(self):
        adapter = RealManAdapter({"max_grid_age_s": 1.0})
        adapter._bridge = SimpleNamespace(check=lambda: None)
        adapter._receiver = SimpleNamespace(
            latest_frame_meta={"T_map_base": None, "timestamp_ns": time.time_ns() - 3_000_000_000},
            latest_frame_mono=time.monotonic() - 3,
            latest_grid={"map_id": "lab", "source_received_at_ns": 123},
            latest_grid_mono=time.monotonic() - 2,
        )
        health = adapter.check_health()
        self.assertFalse(health["rgbd_ready"])
        self.assertFalse(health["grid_ready"])
        with self.assertRaisesRegex(RuntimeError, "stale"):
            adapter.get_occupancy_grid()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            adapter.get_pose()
        adapter._receiver.latest_grid_mono = time.monotonic()
        self.assertEqual(adapter.get_occupancy_grid(), {"map_id": "lab"})

    def test_l4_has_no_ros2_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "Robot adapter client"):
            get_robot_pose(None, {"use_legacy_ros2": True})
        with self.assertRaisesRegex(RuntimeError, "Robot adapter client"):
            navigate_to(None, None, {"nav_action": "/navigate_to_pose"},
                        x=1.0, y=2.0, dry_run=True)


if __name__ == "__main__":
    unittest.main()
