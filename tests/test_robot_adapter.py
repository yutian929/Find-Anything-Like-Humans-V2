"""The L2 mock and ZeroMQ control plane must work without ROS2."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import msgpack
import zmq

from falhv2.robot_adapter.client import RobotAdapterClient
from falhv2.robot_adapter.base import PROTOCOL_VERSION


class RobotAdapterTests(unittest.TestCase):
    def test_mock_zmq_control_and_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            endpoint = "ipc://" + str(Path(directory) / "robot.ipc")
            process = subprocess.Popen(
                [sys.executable, "-m", "falhv2.robot_adapter.service", "mock", "--endpoint", endpoint],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                client = RobotAdapterClient(endpoint, timeout_s=0.2)
                for _ in range(30):
                    try:
                        client.health()
                        break
                    except Exception:
                        time.sleep(0.1)
                self.assertEqual(client.health()["protocol_version"], PROTOCOL_VERSION)
                self.assertIn("footprint_width_m", client.get_robot_spec()["robot"])
                self.assertEqual(client.navigate_to_pose(1, 2, 0, dry_run=True)["status"], "succeeded")
                self.assertEqual(client.get_pose()["x"], 0.0)
                with zmq.Context.instance().socket(zmq.REQ) as request:
                    request.setsockopt(zmq.LINGER, 0)
                    request.connect(endpoint)
                    request.send(msgpack.packb({"version": 1, "method": "get_pose"}))
                    self.assertTrue(request.poll(1000))
                    self.assertIn("protocol version", msgpack.unpackb(request.recv(), raw=False)["error"])
                with zmq.Context() as context, context.socket(zmq.SUB) as subscriber:
                    subscriber.setsockopt(zmq.SUBSCRIBE, b"")
                    subscriber.connect(client.stream_endpoint)
                    seen = set()
                    deadline = time.monotonic() + 3
                    while time.monotonic() < deadline and seen != {b"slam.grid", b"rgbd.pose"}:
                        if subscriber.poll(300):
                            parts = subscriber.recv_multipart()
                            self.assertIn(msgpack.unpackb(parts[1], raw=False)["type"],
                                          {"slam_grid", "rgbd_pose"})
                            seen.add(parts[0])
                    self.assertEqual(seen, {b"slam.grid", b"rgbd.pose"})
            finally:
                process.terminate()
                process.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
