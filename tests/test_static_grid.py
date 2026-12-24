"""Saved-map correction at the L2 boundary. No running robot is needed."""
from array import array
from concurrent.futures import Future
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import msgpack
import numpy as np
import yaml

from falhv2.config import load_config
from falhv2.robot_adapter.models import GridData
from falhv2.robot_adapter.ros2.bridge_process import Ros2BridgeProcess
from falhv2.robot_adapter.ros2.static_grid import StaticGrid


class StaticGridTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "map_manifest.json"
        self.state = self.root / "runtime_pose_state.yaml"
        self.logger = Mock()
        self.grid = StaticGrid(str(self.manifest), self.logger)
        self.info = SimpleNamespace(width=3, height=2, resolution=float(np.float32(.05)),
                                    origin=SimpleNamespace(position=SimpleNamespace(x=-1., y=2.)))
        self.raw = array("b", [0, -1, 0, 100, 0, 0])
        self.pixels = [0, 205, 254, 255, 127, 197]
        self.write_map("first", self.pixels)
        self.select("first")

    def write_map(self, name, pixels, **options):
        pgm = self.root / (name + ".pgm")
        pgm.write_bytes(b"P5\n# top row first\n3 2\n255\n" + bytes(pixels))
        cfg = dict(image=pgm.name, origin=[-1, 2, 0], resolution=.05, mode="trinary",
                   negate=0, free_thresh=.25, occupied_thresh=.65)
        cfg.update(options)
        pgm.with_suffix(".yaml").write_text(yaml.safe_dump(cfg))

    def select(self, name):
        entry = dict(is_current=True, map_id=name, map_yaml=str(self.root / (name+".yaml")))
        self.manifest.write_text(json.dumps({"maps": [dict(entry, is_current=False), entry]}))

    def read(self):
        return self.grid.restore(self.raw, self.info, 0.)

    def test_profile_and_bridge_opt_in(self):
        config = Path(__file__).resolve().parents[1] / "configs/falhv2.yaml"
        for robot in ("jicheng", "realman"):
            ros = load_config(config, robot_override=robot, use_session=False).adapter_config()["ros2"]
            bridge = Ros2BridgeProcess(dict(ros, launch=True, setup_scripts=[__file__]),
                                       {"rgbd_endpoint": "ipc://@grid-test"})
            with patch("subprocess.Popen") as spawn:
                bridge.start()
                args = spawn.call_args.args[0]
            if robot == "jicheng":
                self.assertEqual(args[args.index("--map-manifest") + 1], "~/maps/map_manifest.json")
            else:
                self.assertNotIn("--map-manifest", args)

    def test_ros_order_unknowns_and_corrected_digest(self):
        original = self.raw[:]
        cells = self.read()
        grid = GridData.from_ros_occupancy_grid(cells, 3, 2, .05, -1, 2)
        self.assertEqual(grid.rows, ("#?.", ".??"))
        self.assertEqual(self.raw, original)
        self.assertNotEqual(grid.content_sha256,
                            GridData.from_ros_occupancy_grid(original, 3, 2, .05, -1, 2).content_sha256)
        self.assertIs(self.grid.restore(cells, self.info, 0.), cells)
        self.write_map("first", self.pixels, free_thresh=.196)
        self.assertIs(self.grid.restore(cells, self.info, 0.), cells)

    def test_switch_and_overwrite_same_dimensions_and_same_raw_occupancy(self):
        with patch.object(cv2, "imread", wraps=cv2.imread) as read:
            np.testing.assert_array_equal(self.read().ravel(), [0, -1, -1, 100, -1, 0])
            self.read()
            self.assertEqual(read.call_count, 1)
            self.write_map("second", [0, 254, 205, 255, 127, 254])
            self.select("second")
            np.testing.assert_array_equal(self.read().ravel(), [0, -1, 0, 100, 0, -1])
            # Replace only the image. The YAML and the manifest stay unchanged.
            (self.root / "first.pgm").replace(self.root / "second.pgm")
            np.testing.assert_array_equal(self.read().ravel(), [0, -1, -1, 100, -1, 0])
            self.assertEqual(read.call_count, 3)

    def test_never_apply_stale_or_different_map(self):
        self.read()
        self.state.write_text("mode: Mapping\n")
        self.assertIs(self.read(), self.raw)
        self.state.write_text("mode: LocalizationAndNavigation\ncurrent_map_id: second\n")
        self.assertIs(self.read(), self.raw)
        self.state.write_text("mode: LocalizationAndNavigation\ncurrent_map_id: first\n")
        self.assertIsNot(self.read(), self.raw)
        other = self.raw[:]
        other[0] = 100
        self.assertIs(self.grid.restore(other, self.info, 0.), other)
        self.assertIs(self.grid.restore(self.raw, self.info, math.pi/2), self.raw)
        self.info.origin.position.x += .05
        self.assertIs(self.read(), self.raw)
        self.info.origin.position.x = -1.
        self.info.width, self.info.height = 2, 3
        self.assertIs(self.read(), self.raw)

    def test_topic_and_get_map_refresh_use_the_same_correction(self):
        try:
            from nav_msgs.msg import OccupancyGrid
            from falhv2.robot_adapter.ros2.rgbd_slam_node import L2RgbdSlamBridge
        except ModuleNotFoundError as exc:
            if exc.name not in {"nav_msgs", "rclpy", "message_filters", "tf2_ros", "sensor_msgs"}:
                raise
            self.skipTest("ROS2 environment required")
        msg = OccupancyGrid()
        msg.header.frame_id = "map"
        msg.header.stamp.sec = 12
        msg.info.width, msg.info.height, msg.info.resolution = 3, 2, .05
        msg.info.origin.position.x, msg.info.origin.position.y = -1., 2.
        msg.info.origin.orientation.w = 1.
        msg.data = self.raw
        node = SimpleNamespace(options=SimpleNamespace(target_frame="map", map_id=None),
                               grid_revision=0, publisher=Mock(), grid_topic=b"slam.grid",
                               static_grid=self.grid, get_logger=lambda: self.logger)
        node.on_map = L2RgbdSlamBridge.on_map.__get__(node)
        node.on_map(msg)
        original = node.latest_grid_data
        self.assertEqual(original.rows, ("#?.", ".??"))
        self.assertEqual(original.timestamp_ns, 12_000_000_000)
        self.assertEqual(original.revision, 1)

        def refresh():
            request = Future()
            request.set_result(SimpleNamespace(map=msg))
            node.map_request = (request, node.last_grid_received + 1)
            L2RgbdSlamBridge.refresh_static_grid(node)

        refresh()
        self.assertEqual(node.latest_grid_data, original)
        self.write_map("second", [0, 254, 205, 255, 127, 254])
        self.select("second")
        refresh()
        payload = msgpack.unpackb(node.latest_grid_payload, raw=False)
        self.assertEqual(payload["revision"], 2)
        self.assertEqual(payload["rows"], ["#.?", ".?."])
        self.assertNotEqual(payload["content_sha256"], original.content_sha256)
        self.assertEqual(node.publisher.send_multipart.call_count, 3)

    def test_missing_files_partial_writes_or_unsupported_maps_pass_through(self):
        for options in (dict(mode="scale"), dict(negate=1), dict(image="missing.pgm"),
                        dict(resolution=.1), dict(free_thresh=.196)):
            with self.subTest(options=options):
                self.write_map("first", self.pixels, **options)
                self.assertIs(self.read(), self.raw)
        for text in ("{", "{}", '{"maps":[]}', '{"maps":[{"is_current":true},{"is_current":true}]}'):
            self.manifest.write_text(text)
            self.assertIs(self.read(), self.raw)
        self.manifest.unlink()
        self.assertIs(self.read(), self.raw)
        self.select("first")
        self.write_map("first", self.pixels)
        self.assertIsNot(self.read(), self.raw)
