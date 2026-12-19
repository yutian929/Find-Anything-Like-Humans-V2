"""Exercise the RealMan profiles without requiring ROS or a physical camera."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from falhv2.config import load_config
from falhv2.robot_adapter.ros2.bridge_process import Ros2BridgeProcess
from falhv2.robot_adapter.ros2.rgbd_preprocess import RgbdPreprocessor


def info():
    return SimpleNamespace(width=1280, height=720, header=SimpleNamespace(frame_id="optical"),
                           distortion_model="plumb_bob", d=[0.] * 5,
                           k=[606.72, 0., 634.65, 0., 606.83, 364.68, 0., 0., 1.])


class RgbdTests(unittest.TestCase):
    def setUp(self):
        self.ros = load_config(robot_override="jicheng").adapter_config()["ros2"]
        self.process = RgbdPreprocessor(self.ros["rgbd_preprocess"])
        self.color, self.depth = info(), info()
        self.bgr = np.zeros((720, 1280, 3), np.uint8)
        self.z = np.tile(np.arange(1280, dtype=np.uint16), (720, 1))

    def apply(self):
        return self.process(self.bgr, self.z, self.color, self.depth, "optical")

    def test_profiles_and_bridge_arguments(self):
        self.assertEqual(self.ros["camera_namespace"], "/head_wide_cam")
        bridge = Ros2BridgeProcess(dict(self.ros, launch=True, setup_scripts=[__file__]),
                                   {"rgbd_endpoint": "ipc://@profile-test"})
        with patch("subprocess.Popen") as spawn:
            bridge.start()
            args = spawn.call_args.args[0]
            self.assertIn("--low-latency-rgbd", args)
            self.assertEqual(json.loads(args[args.index("--rgbd-preprocess") + 1]),
                             self.ros["rgbd_preprocess"])
        original = load_config(robot_override="realman").adapter_config()["ros2"]
        self.assertFalse(original.get("low_latency_rgbd", False))
        self.process = RgbdPreprocessor(original.get("rgbd_preprocess", {}))
        bgr, depth, intr = self.apply()
        self.assertIs(bgr, self.bgr)
        self.assertIs(depth, self.z)
        self.assertEqual(intr["width"], 1280)
        self.color.d[0] = -.03
        with self.assertRaises(ValueError):
            self.apply()

    def test_crop_pixel_centers_and_nearest_depth(self):
        bgr, depth, intr = self.apply()
        self.assertEqual(bgr.shape, (480, 640, 3))
        self.assertEqual(depth.shape, (480, 640))
        self.assertEqual(depth.dtype, np.uint16)
        np.testing.assert_array_equal(depth[0], np.rint(160.25 + 1.5 * np.arange(640)))
        np.testing.assert_allclose([intr[k] for k in ("fx", "fy", "ppx", "ppy")],
                                   [404.48, 404.553333, 316.266667, 242.953333])

    def test_cache_and_color_only_correction(self):
        self.bgr[:, :, 0] = self.z % 256
        with patch.object(cv2, "initUndistortRectifyMap", wraps=cv2.initUndistortRectifyMap) as build:
            a, z, _ = self.apply()
            self.apply()
            self.assertEqual(build.call_count, 2)
            self.color.d[0] = -.03
            b, z2, _ = self.apply()
            self.assertEqual(build.call_count, 4)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(z, z2)

    def test_reject_inconsistent_calibration(self):
        self.apply()
        for field, value in [("width", 960), ("header", SimpleNamespace(frame_id="other")),
                             ("k", [1.] * 9), ("d", [.01] * 5)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.depth = info()
                setattr(self.depth, field, value)
                self.apply()
