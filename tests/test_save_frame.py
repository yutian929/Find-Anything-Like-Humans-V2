"""Exercise the installed CLI path with small, deterministic L2 messages."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import msgpack
import numpy as np
import zmq

from falhv2.cli import main
from falhv2.config import load_config


NOW = 1_800_000_000_000_000_000


def packet(offset=0, value=23, valid=True):
    base = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    camera = base.copy()
    camera[2, 3] = 1.5
    meta = dict(version=2, type="rgbd_pose", frame_id=value, timestamp_ns=NOW + offset,
                width=3, height=1, pose_valid=True, map_id="room", depth_scale_m=.00025,
                T_map_base=base.tolist(), T_map_camera=camera.tolist(),
                color_intr=dict(fx=2, fy=3, ppx=1, ppy=0), camera_frame="optical",
                sync=dict(valid=valid, depth_timestamp_ns=NOW + offset - 100))
    return [b"rgbd.pose", msgpack.packb(meta), bytes([value, 4, 9] * 3),
            np.array([0, value, 65535], dtype="<u2").tobytes()]


class SaveFrameTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.config = replace(load_config(select_maps=False), runtime={"outputs_dir": str(self.root)})

    def invoke(self, packets, *args):
        out = StringIO()
        with patch("falhv2.capabilities.cli.load_config", return_value=self.config), \
                patch("falhv2.robot_adapter.stream.time.time_ns", return_value=NOW), \
                patch("falhv2.robot_adapter.stream.zmq.Context.instance") as ctx, redirect_stdout(out):
            socket = ctx.return_value.socket.return_value.__enter__.return_value
            socket.poll.side_effect = [True, False]
            socket.recv_multipart.side_effect = [*packets, zmq.Again()]
            code = main(["save-frame", *args])
        return code, json.loads(out.getvalue())

    def test_round_trip_retains_selected_packet_and_pose(self):
        code, result = self.invoke([packet(-1, 10), packet(200, 33), packet(100, 56), packet(300, 87, False)])
        self.assertEqual((code, result["status"]), (0, "ok"))
        folder = Path(result["directory"])
        self.assertEqual(folder.parent, self.root / "frames")
        meta = json.loads((folder / "meta.json").read_text())
        self.assertEqual(meta["timestamp_ns"], NOW + 200)
        self.assertEqual(meta["sync"]["depth_timestamp_ns"], NOW + 100)
        self.assertEqual(meta["intrinsics"]["cx"], 1)
        self.assertEqual(meta["robot_pose"]["yaw_deg"], 90)
        self.assertEqual(meta["robot_pose"]["x"], 1)
        np.testing.assert_allclose(np.array(meta["T_map_base"]) @ meta["T_base_camera"], meta["T_map_camera"])
        rgb = cv2.imread(str(folder / "rgb.png"))[:, :, ::-1]
        np.testing.assert_array_equal(rgb, [[[33, 4, 9]] * 3])
        raw = cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(raw.dtype, np.uint16)
        np.testing.assert_array_equal(raw, [[0, 33, 65535]])
        metric = np.load(folder / "depth_m.npy", allow_pickle=False)
        self.assertEqual(metric.dtype, np.float32)
        np.testing.assert_allclose(metric, raw * meta["depth_scale_m"])
        np.testing.assert_array_equal(cv2.imread(str(folder / "depth_preview.png"))[0, 0], [0, 0, 0])
        self.assertEqual(result["valid_depth_pixels"], 2)

    def test_custom_directory_and_repeat_capture(self):
        args = ("-o", str(self.root / "samples"), "--frame-timeout-s", "4")
        first, second = [Path(self.invoke([packet()], *args)[1]["directory"]) for _ in range(2)]
        self.assertNotEqual(first, second)
        self.assertEqual(set((self.root / "samples").iterdir()), {first, second})

    def test_pre_request_frame_cannot_be_exported(self):
        code, result = self.invoke([packet(-1)])
        self.assertEqual((code, result["status"]), (1, "frame_unavailable"))
        self.assertFalse(list(self.root.iterdir()))

    def test_replay_never_subscribes_to_live_stream(self):
        self.config = replace(self.config, session={"source": "replay"})
        with patch("falhv2.capabilities.save_frame.capture_rgbd_pose") as read:
            code, result = self.invoke([])
        read.assert_not_called()
        self.assertEqual((code, result["status"]), (1, "replay_unavailable"))

    def test_failed_write_cleans_up_partial_sample(self):
        with patch("falhv2.capabilities.save_frame.np.save", side_effect=OSError("disk full")):
            code, result = self.invoke([packet()], "-o", str(self.root))
        self.assertEqual((code, result["error"]), (1, "disk full"))
        self.assertFalse(list(self.root.iterdir()))
