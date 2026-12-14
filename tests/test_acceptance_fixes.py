"""Verification tests for 5-layer boundaries, CLI ergonomics, and config handling."""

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
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.paths import PACKAGED_CONFIGS, resolve_model_path
from falhv2.robot_adapter.adapters.realman import RealManAdapter
from falhv2.robot_adapter.models import pose_2d_to_matrix


class AcceptanceFixTests(unittest.TestCase):
    def test_focused_map_stores_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj_store = ObjectMapStore(root / "object.db")
            snap_store = SnapshotMapStore(obj_store, root / "snapshot.db", root / "snaps")
            obj_store.ensure_initialized(map_id="lab")
            res_obj = obj_store.reset_boxes()
            res_snap = snap_store.reset_snapshots()
            self.assertEqual(res_obj["cleared_boxes"], 0)
            self.assertEqual(res_snap["cleared_snapshots"], 0)

    def test_realman_get_pose_uses_fresh_telemetry(self):
        adapter = RealManAdapter({"ros2": {}})
        t_mat = pose_2d_to_matrix(1.5, -2.25, 0.5)
        adapter._receiver = SimpleNamespace(
            latest_frame_meta={"T_map_base": t_mat.tolist(), "timestamp_ns": time.time_ns()},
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
            "timestamp_ns": time.time_ns(),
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
            "import sys; import falhv2.map_maintainer.object_map.maintainer; "
            "assert not any(m.startswith('falhv2.robot_adapter.ros2') for m in sys.modules)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_map_daemon_loads_default_instance_algorithm(self):
        from falhv2.config import load_config
        from falhv2.map_maintainer.object_map.instance_mapping.algorithm import InstanceMapAlgorithm
        from falhv2.map_maintainer.object_map.maintainer import load_algorithm

        algorithm = load_algorithm(load_config().capability_config())
        self.assertIsInstance(algorithm, InstanceMapAlgorithm)

    def test_cli_help_cmd_and_global_config(self):
        import shutil
        from falhv2.paths import SOURCE_ROOT

        self.assertEqual(cli_main(["--help"]), 0)
        with self.assertRaises(UnconfiguredAgentError):
            StubAgentDecisionEngine().run("找杯子", None)
        with tempfile.TemporaryDirectory() as tmp:
            cfgs = Path(tmp) / "configs"
            shutil.copytree(SOURCE_ROOT / "configs", cfgs)
            (cfgs / "L5_agent.yaml").write_text("enabled: false\n", encoding="utf-8")
            self.assertEqual(cli_main(["--config", str(cfgs / "falhv2.yaml"), "cmd", "帮我找蓝色马克杯"]), 3)

    def test_models_dir_and_packaged_configs_symlink(self):
        self.assertTrue((PACKAGED_CONFIGS / "falhv2.yaml").is_file())
        old = os.environ.get("FALHV2_MODELS_DIR")
        try:
            os.environ["FALHV2_MODELS_DIR"] = "/tmp/custom_models"
            self.assertEqual(resolve_model_path("huggingface"), str(Path("/tmp/custom_models/huggingface").resolve()))
        finally:
            if old is None:
                os.environ.pop("FALHV2_MODELS_DIR", None)
            else:
                os.environ["FALHV2_MODELS_DIR"] = old


if __name__ == "__main__":
    unittest.main()
