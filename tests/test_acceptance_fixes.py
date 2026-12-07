"""Verification tests for 5-layer boundaries, CLI ergonomics, portable checkpoints, and config handling."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from falhv2.agent import StubAgentDecisionEngine, UnconfiguredAgentError
from falhv2.cli import main as cli_main
from falhv2.map_maintainer.daemon import _parse_endpoint_host_port
from falhv2.map_maintainer.object.store import ObjectMapStore, encode_tracker, restore_tracker
from falhv2.map_maintainer.object.tracking.instance_manager import GlobalInstance, OBB, ReferenceView
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.paths import PACKAGED_CONFIGS, resolve_model_path
from falhv2.robot_adapter.adapters.realman import RealManAdapter
from falhv2.robot_adapter.models import pose_2d_to_matrix


class AcceptanceFixTests(unittest.TestCase):
    def test_portable_checkpoint_is_pickle_free(self):
        pts = np.array([[1.0, 2.0, 0.5], [1.1, 2.1, 0.6]], dtype=np.float32)
        rgb = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
        feat = np.array([0.25, 0.75], dtype=np.float32)
        box = OBB(np.array([1.0, 2.0, 0.5], dtype=np.float32), np.eye(3, dtype=np.float32),
                  np.array([0.3, 0.3, 0.3], dtype=np.float32))
        ref = ReferenceView(
            feature=feat, points_world=pts, camera_world=np.zeros(3, dtype=np.float32),
            quality=0.88, qualified=True, point_rgb=rgb, source_frame_id=42,
            source_timestamp_ns=123456, bbox_world=box, truncated=False, metrics={"iou": 0.9},
        )
        inst = GlobalInstance(
            global_id=7, candidate_id=3, registered_ns=1000, bbox=box, references=[ref],
            display_reference=ref, geometry_version=4,
        )
        src = SimpleNamespace(globals={7: inst}, next_global_id=8, next_candidate_id=4, _identity_step=9)
        blob = encode_tracker(src)
        self.assertNotIn(b"GlobalInstance", blob)

        dst = SimpleNamespace(globals={}, next_global_id=1, next_candidate_id=1, _identity_step=0)
        self.assertEqual(restore_tracker(dst, blob), 1)
        restored = dst.globals[7]
        self.assertEqual(restored.geometry_version, 4)
        np.testing.assert_array_equal(restored.references[0].points_world, pts)
        np.testing.assert_array_equal(restored.references[0].point_rgb, rgb)
        np.testing.assert_array_equal(restored.display_reference.feature, feat)
        self.assertEqual(restored.references[0].metrics["iou"], 0.9)

    def test_focused_map_stores_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj_store = ObjectMapStore(root / "object.db", root / "snapshot.db", root / "refs")
            snap_store = SnapshotMapStore(root / "object.db", root / "snapshot.db", root / "snaps")
            obj_store.ensure_initialized(map_id="lab")
            res_obj = obj_store.reset_objects()
            res_snap = snap_store.reset_snapshots()
            self.assertEqual(res_obj["cleared_instances"], 0)
            self.assertEqual(res_snap["cleared_snapshots"], 0)

    def test_realman_get_pose_uses_fresh_telemetry(self):
        adapter = RealManAdapter({"ros2": {}})
        t_mat = pose_2d_to_matrix(1.5, -2.25, 0.5)
        adapter._receiver = SimpleNamespace(
            latest_frame_meta={"T_map_base": t_mat.tolist(), "timestamp_ns": 999},
            latest_frame_mono=time.monotonic(),
        )
        pose = adapter.get_pose()
        self.assertEqual(pose["source"], "telemetry")
        self.assertAlmostEqual(pose["x"], 1.5, places=5)
        self.assertAlmostEqual(pose["y"], -2.25, places=5)
        self.assertAlmostEqual(pose["yaw_rad"], 0.5, places=5)

    def test_realman_camera_calibration_tracks_lift_and_rejects_stale_frames(self):
        adapter = RealManAdapter({})
        transform = np.eye(4, dtype=np.float64)
        transform[2, 3] = 1.39
        meta = {
            "color_intr": {"width": 640, "height": 480, "fx": 368.4, "fy": 368.3,
                           "ppx": 318.3, "ppy": 244.4},
            "T_base_camera": transform.tolist(),
        }
        receiver = SimpleNamespace(latest_frame_meta=meta, latest_frame_mono=time.monotonic())
        adapter._receiver = receiver
        first = adapter.get_camera_calibration()
        self.assertAlmostEqual(first["mount"]["position_in_base_m"][2], 1.39)
        self.assertAlmostEqual(first["camera"]["fx"], 368.4)

        transform[2, 3] = 1.69
        receiver.latest_frame_meta = {**meta, "T_base_camera": transform.tolist()}
        second = adapter.get_camera_calibration()
        self.assertAlmostEqual(second["mount"]["position_in_base_m"][2], 1.69)

        receiver.latest_frame_mono = time.monotonic() - 3.0
        with self.assertRaisesRegex(RuntimeError, "stale"):
            adapter.get_camera_calibration()

    def test_l3_maintainer_does_not_import_ros2(self):
        code = (
            "import sys; import falhv2.map_maintainer.object.maintainer; "
            "assert not any(m.startswith('falhv2.robot_adapter.ros2') for m in sys.modules)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cli_help_cmd_and_global_config(self):
        self.assertEqual(cli_main(["--help"]), 0)
        self.assertEqual(cli_main(["cmd", "帮我找蓝色马克杯"]), 3)
        with self.assertRaises(UnconfiguredAgentError):
            StubAgentDecisionEngine().run("找杯子", None)
        self.assertEqual(_parse_endpoint_host_port("http://0.0.0.0:19999/v1/vector_query"), ("0.0.0.0", 19999))

    def test_models_dir_and_packaged_configs_symlink(self):
        self.assertTrue((PACKAGED_CONFIGS / "falhv2.yaml").is_file())
        old = os.environ.get("FALHV2_MODELS_DIR")
        try:
            os.environ["FALHV2_MODELS_DIR"] = "/tmp/custom_models"
            self.assertEqual(resolve_model_path("huggingface"), "/tmp/custom_models/huggingface")
        finally:
            if old is None:
                os.environ.pop("FALHV2_MODELS_DIR", None)
            else:
                os.environ["FALHV2_MODELS_DIR"] = old


if __name__ == "__main__":
    unittest.main()
