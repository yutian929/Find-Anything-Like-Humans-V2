"""L2 clock alignment, freshness, and upper-layer boundary checks."""

import time
import unittest
import os
from types import SimpleNamespace
from unittest.mock import patch
import msgpack
import numpy as np
from scipy.spatial.transform import Rotation
import zmq

from falhv2.capabilities.navigation.service import get_robot_pose, navigate_to
from falhv2.robot_adapter.adapters.realman import RealManAdapter
from falhv2.robot_adapter.models import camera_in_base
from falhv2.robot_adapter.ros2.bridge_process import Ros2BridgeProcess
from falhv2.robot_adapter.stream import decode_rgbd_pose, receive_stream_parts
from falhv2.robot_adapter.telemetry import AdapterTelemetry
from falhv2.robot_adapter.timing import closest_odom, validate_rgbd_timing


class L2TimeBoundaryTests(unittest.TestCase):
    def test_camera_in_base_matches_general_inverse(self):
        rng = np.random.default_rng(214)
        poses = np.tile(np.eye(4), (64, 1, 1))
        poses[:, :3, :3] = Rotation.random(len(poses), random_state=rng).as_matrix()
        poses[:, :3, 3] = rng.uniform(-10, 10, (len(poses), 3))
        for base, camera in zip(poses[::2], poses[1::2]):
            relative = camera_in_base(base, camera)
            np.testing.assert_allclose(relative, np.linalg.inv(base) @ camera, atol=1e-12)
            np.testing.assert_allclose(base @ relative, camera, atol=1e-12)

    def test_bridge_limits_only_its_own_blas_pool(self):
        bridge = Ros2BridgeProcess({"launch": True, "setup_scripts": [__file__]},
                                   {"rgbd_endpoint": "ipc://@bridge-test"})
        with patch.dict(os.environ, OPENBLAS_NUM_THREADS="8"), patch("subprocess.Popen") as spawn:
            bridge.start()
            self.assertEqual(spawn.call_args.kwargs["env"]["OPENBLAS_NUM_THREADS"], "1")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "8")

    def test_stream_views_keep_their_message_alive_until_decoding(self):
        meta = dict(type="rgbd_pose", version=2, pose_valid=True, width=2, height=1,
                    timestamp_ns=time.time_ns(), frame_id=1, depth_scale_m=.001,
                    color_intr=dict(fx=1, fy=1, ppx=0, ppy=0),
                    T_map_camera=np.eye(4).tolist(), T_map_base=np.eye(4).tolist())
        packet = [b"rgbd.pose", msgpack.packb(meta), bytes(range(6)), b"\xe8\x03\xd0\x07"]
        with zmq.Context() as ctx, ctx.socket(zmq.PAIR) as tx, ctx.socket(zmq.PAIR) as rx:
            tx.bind("inproc://test-borrowed")
            rx.connect("inproc://test-borrowed")
            tx.send_multipart(packet)
            saved = receive_stream_parts(rx)
            tx.send_multipart([*packet[:2], b"\0" * 6, packet[3]])
            receive_stream_parts(rx)
        self.assertIsInstance(saved[2], memoryview)
        receiver = AdapterTelemetry("ipc://@unused")
        receiver._ingest(saved)
        self.assertEqual(receiver.latest_frame_meta["frame_id"], 1)
        decoded = decode_rgbd_pose(saved)
        np.testing.assert_array_equal(decoded.rgb.ravel(), np.arange(6))
        np.testing.assert_allclose(decoded.depth_m, [[1., 2.]])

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
