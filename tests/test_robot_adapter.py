"""The L2 mock and RPC must work without ROS2."""

import socket
import subprocess
import sys
import time
import unittest
import msgpack
import zmq

from falhv2.robot_adapter.client import RobotAdapterClient


class RobotAdapterTests(unittest.TestCase):
    def test_mock_rpc(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        process = subprocess.Popen([sys.executable, "-m", "falhv2.robot_adapter.service",
                                    "mock", "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            client = RobotAdapterClient(f"http://127.0.0.1:{port}", timeout_s=0.2)
            for _ in range(30):
                try:
                    client.health()
                    break
                except Exception:
                    time.sleep(0.1)
            self.assertEqual(client.health()["protocol_version"], 1)
            self.assertIn("footprint_width_m", client.get_robot_spec()["robot"])
            self.assertEqual(client.navigate_to_pose(1, 2, 0, dry_run=True)["status"], "succeeded")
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
