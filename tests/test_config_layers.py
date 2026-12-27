"""Config ownership and composition checks; no ROS2 or robot movement."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import yaml

from falhv2.capabilities.cli import main as capability_cli_main
from falhv2.capabilities.registry import CapabilityRegistry
from falhv2.config import load_config
from falhv2.map_maintainer.daemon import main as map_daemon_main
from falhv2.paths import SOURCE_ROOT
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.models import GridData


class LayerConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.configs = Path(self.tmp.name) / "configs"
        shutil.copytree(SOURCE_ROOT / "configs", self.configs)
        self.root = self.configs / "falhv2.yaml"

    def test_effective_values_and_robot_independence(self):
        config = load_config(self.root)
        adapter = config.adapter_config()
        self.assertEqual(config.robot, "jicheng")
        self.assertEqual(adapter["stream_endpoint"], "ipc:///tmp/falhv2_robot_stream.ipc")
        self.assertEqual(adapter["ros2"]["sync_slop_ms"], 15.0)
        self.assertEqual(adapter["ros2"]["camera_namespace"], "/head_wide_cam")
        self.assertEqual(adapter["max_grid_age_s"], 30.0)
        self.assertEqual(adapter["max_telemetry_age_s"], 2.0)
        self.assertEqual(set(config.l4), {"plan-anchors", "visual-search", "vector-search", "navigate"})
        self.assertEqual(config.capability_config()["plan-anchors"]["yaw_step_deg"], 30.0)
        plan = config.l4["plan-anchors"]
        self.assertEqual((plan["min_distance_m"], plan["max_distance_m"]), (0.2, 3.0))
        self.assertEqual(plan["min_in_frame_fraction"], 0.8)
        self.assertEqual(plan["min_visible_pixels"], 400.0)
        self.assertEqual(plan["min_observation_score"], 0.5)
        self.assertNotIn("use_live_db_camera_calibration", config.l4["plan-anchors"])
        self.assertNotIn("sync_l2_grid_on_replan", config.l4["plan-anchors"])
        self.assertEqual(config.capability_config()["maps"]["object_db"], "./data/maps/object.db")
        mock_ros = load_config(self.root, robot_override="mock").adapter_config()["ros2"]
        self.assertEqual(mock_ros["sync_slop_ms"], 15.0)
        self.assertNotIn("camera_namespace", mock_ros)

    def test_legacy_camera_keeps_recorded_distances_and_reads_missing_l4_thresholds(self):
        from falhv2.capabilities.anchor_planning.observation_model import ObservationSettings, PointCamera

        path = self.configs / "L4_capabilities.yaml"
        l4 = yaml.safe_load(path.read_text(encoding="utf-8"))
        l4["plan-anchors"]["min_visible_pixels"] = 720
        path.write_text(yaml.safe_dump(l4), encoding="utf-8")
        camera = MockRobotAdapter().get_camera_calibration()
        camera["observation_quality"] = {"min_distance_m": 0.1, "max_distance_m": 2.5}
        with patch.dict("os.environ", {"FALHV2_CONFIG": str(self.root)}):
            model = PointCamera(camera)
        self.assertEqual((model.min_distance, model.max_distance), (0.1, 2.5))
        self.assertEqual(ObservationSettings.from_config(model.config).min_visible_pixels, 720)
        self.assertNotIn("min_visible_pixels", camera["observation_quality"])

    def test_region_settings_are_optional_for_existing_configs_and_checked_when_supplied(self):
        path = self.configs / "L4_capabilities.yaml"
        l4 = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings = l4["plan-anchors"].pop("region_planning")
        path.write_text(yaml.safe_dump(l4), encoding="utf-8")
        self.assertNotIn("region_planning", load_config(self.root).l4["plan-anchors"])
        l4["plan-anchors"]["region_planning"] = {**settings, "frame_margin": 0.5}
        path.write_text(yaml.safe_dump(l4), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frame_margin"):
            load_config(self.root)

    def test_anchor_thresholds_reject_invalid_values(self):
        path = self.configs / "L4_capabilities.yaml"
        original = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key, value in (("min_distance_m", -0.1), ("max_distance_m", 0.2),
                           ("min_in_frame_fraction", 1.1), ("min_visible_pixels", 0),
                           ("min_observation_score", 0), ("min_visible_pixels", True),
                           ("max_distance_m", float("inf")), ("min_distance_m", "0.2")):
            with self.subTest(key=key, value=value):
                plan = {**original["plan-anchors"], key: value}
                path.write_text(yaml.safe_dump({**original, "plan-anchors": plan}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, key):
                    load_config(self.root)

    def test_anchor_thresholds_override_legacy_camera_and_reach_export(self):
        path = self.configs / "L4_capabilities.yaml"
        l4 = yaml.safe_load(path.read_text(encoding="utf-8"))
        thresholds = dict(min_distance_m=0.3, max_distance_m=4.0, min_in_frame_fraction=0.9,
                          min_visible_pixels=500.0, min_observation_score=0.55)
        l4["plan-anchors"].update(thresholds)
        path.write_text(yaml.safe_dump(l4), encoding="utf-8")

        # One safe station at (0.5, 0.5). The object is 3.2 m from the camera.
        grid = GridData.from_ros_occupancy_grid([0], 1, 1, 1.0, 0, 0, map_id="mock")
        camera = MockRobotAdapter().get_camera_calibration()
        self.assertEqual(camera["observation_quality"], {})
        camera["mount"]["pitch_deg"] = 0.0
        camera["observation_quality"] = {"max_distance_m": 3.0, "min_visible_pixels": 1e6, "sample_grid": 16}
        with patch.dict("os.environ", {"FALHV2_HOME": self.tmp.name, "FALHV2_SESSION": ""}):
            registry = CapabilityRegistry(self.root)
            registry.robot_client = MockRobotAdapter({"grid": asdict(grid), "camera_calibration": camera})
            registry.objects.replace_boxes({"frame_id": 1, "timestamp_ns": 1, "boxes": [
                {"id": 1, "corners_map": [[x, y, z] for x in (3.6, 3.8)
                                           for y in (0.4, 0.6) for z in (0.9, 1.1)]}
            ]}, map_id="mock")
            result = registry.plan_anchors()

        self.assertEqual(result["covered_object_ids"], ["global-1"])
        plan = json.loads(Path(result["exports"]["plan_json"]).read_text(encoding="utf-8"))
        expected = {**thresholds, "sample_grid": 16}
        self.assertEqual(plan["camera_config"]["observation_quality"], expected)
        self.assertEqual(plan["configuration"]["camera"]["observation_quality"], expected)
        for key in ("min_in_frame_fraction", "min_visible_pixels", "min_observation_score", "sample_grid"):
            self.assertEqual(plan["observation_settings"][key], expected[key])
        self.assertEqual(camera["observation_quality"]["max_distance_m"], 3.0)

    def test_object_map_config_is_owned_by_l3(self):
        from falhv2.map_maintainer.object_map.instance_mapping.config import load_config as load_object_map

        system = load_config(self.root)
        self.assertNotIn("object_algorithm_config", system.l3["map_maintainer"])
        self.assertFalse((self.configs / "instance_mapping.yaml").exists())
        settings = load_object_map(system.l3["object_map"], models_dir=system.runtime["models_dir"])
        self.assertEqual(settings.blas_threads, 1)
        self.assertEqual(settings.map_database.path.name, "checkpoint.sqlite3")
        self.assertEqual(settings.map_database.path.parent.name, "object_map")
        l3_path = self.configs / "L3_map_maintainer.yaml"
        l3 = yaml.safe_load(l3_path.read_text(encoding="utf-8"))
        l3["object_map"]["map_database"]["checkpoint_interval_s"] = -1
        l3_path.write_text(yaml.safe_dump(l3), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checkpoint_interval_s"):
            load_config(self.root)

    def test_layer_path_is_relative_to_root_config(self):
        data = yaml.safe_load(self.root.read_text(encoding="utf-8"))
        data["layers"]["L2"] = "nested/custom_l2.yaml"
        (self.configs / "nested").mkdir()
        (self.configs / "nested" / "custom_l2.yaml").write_text(
            (self.configs / "L2_robot_adapter.yaml").read_text(encoding="utf-8").replace(
                "sync_slop_ms: 15.0", "sync_slop_ms: 12.0"
            ), encoding="utf-8",
        )
        self.root.write_text(yaml.safe_dump(data), encoding="utf-8")
        self.assertEqual(load_config(self.root).adapter_config()["ros2"]["sync_slop_ms"], 12.0)

    def test_dashboard_refresh_intervals_are_configurable_and_positive(self):
        data = yaml.safe_load(self.root.read_text(encoding="utf-8"))
        self.assertIs(load_config(self.root).dashboard["enabled"], True)
        data["dashboard"]["cloud_refresh_s"] = 45
        self.root.write_text(yaml.safe_dump(data), encoding="utf-8")
        self.assertEqual(load_config(self.root).dashboard["cloud_refresh_s"], 45)
        data["dashboard"]["pose_refresh_s"] = 0
        self.root.write_text(yaml.safe_dump(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dashboard.pose_refresh_s"):
            load_config(self.root)
        data["dashboard"]["pose_refresh_s"] = 2
        data["dashboard"]["enabled"] = "false"
        self.root.write_text(yaml.safe_dump(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dashboard.enabled"):
            load_config(self.root)

    def test_robot_file_cannot_override_generic_timing(self):
        path = self.configs / "robots" / "jicheng.yaml"
        path.write_text(path.read_text(encoding="utf-8") + "\nsync_slop_ms: 1.0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid keys"):
            load_config(self.root)

    def test_l5_http_is_independent_of_agent(self):
        path = self.configs / "L5_agent.yaml"
        defaults = {"enabled": True, "host": "127.0.0.1", "port": 18767}
        self.assertEqual(load_config(self.root).l5["http"], defaults)
        path.write_text("enabled: false\n", encoding="utf-8")
        self.assertEqual(load_config(self.root).l5["http"], defaults)
        path.write_text("enabled: false\nhttp: {enabled: false, port: 18801}\n", encoding="utf-8")
        self.assertEqual(load_config(self.root).l5["http"], dict(defaults, enabled=False, port=18801))
        for item in [dict(port=0), dict(port=True), dict(port=65536), dict(enabled=1), dict(host="bad")]:
            path.write_text(yaml.safe_dump({"enabled": False, "http": item}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "L5.http"):
                load_config(self.root)

    def test_duplicate_key_and_unconfigured_l5_fail_early(self):
        l2 = self.configs / "L2_robot_adapter.yaml"
        l2.write_text(l2.read_text(encoding="utf-8") + "\nsync_slop_ms: 1.0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate YAML key"):
            load_config(self.root)
        l2.write_text((SOURCE_ROOT / "configs" / "L2_robot_adapter.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        (self.configs / "L5_agent.yaml").write_text("enabled: true\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "AgentDecisionEngine"):
            load_config(self.root)

    def test_valen_searches_ignore_retired_thresholds_in_old_configs(self):
        path = self.configs / "L4_capabilities.yaml"
        l4 = yaml.safe_load(path.read_text(encoding="utf-8"))
        valen = l4["visual-search"]
        self.assertEqual(load_config(self.root).l4["visual-search"], valen)
        for prefix in ("", "instant_"):
            with self.subTest(prefix=prefix):
                retired = {prefix + "predicate_min": .83, prefix + "bbox_min": .79}
                self.assertTrue(valen.keys().isdisjoint(retired))
                l4["visual-search"] = {**valen, **retired}
                path.write_text(yaml.safe_dump(l4), encoding="utf-8")
                self.assertEqual(load_config(self.root).l4["visual-search"], valen)

    def test_valen_server_reads_selected_l4_and_shared_model_root(self):
        l4_path = self.configs / "L4_capabilities.yaml"
        l4 = yaml.safe_load(l4_path.read_text(encoding="utf-8"))
        l4["visual-search"]["endpoint"] = "http://127.0.0.1:19995/v1/decisions"
        l4_path.write_text(yaml.safe_dump(l4), encoding="utf-8")
        with patch("falhv2.capabilities.visual_search.cuda_server.serve_valen_cuda", return_value=0) as serve:
            self.assertEqual(capability_cli_main(["--config", str(self.root), "valen-serve"]), 0)
        self.assertEqual(serve.call_args.kwargs["port"], 19995)
        self.assertEqual(serve.call_args.kwargs["hf_model_id"], "Valen-Team/Valen-Decision-1.5-4B")
        self.assertEqual(l4["visual-search"]["model_alias"], "valen-4b")
        self.assertEqual(serve.call_args.kwargs["batch_size"], 4)
        self.assertEqual(serve.call_args.kwargs["batch_max_tokens"], 32768)
        self.assertEqual(serve.call_args.kwargs["hf_home"], str(Path("/home/realman/ke2/models_weights/huggingface-ke2").resolve()))

    def test_snapshot_directory_follows_l3_config(self):
        l3_path = self.configs / "L3_map_maintainer.yaml"
        l3 = yaml.safe_load(l3_path.read_text(encoding="utf-8"))
        snapshots_dir = Path(self.tmp.name) / "my_snapshots"
        l3["maps"]["snapshots_dir"] = str(snapshots_dir)
        l3_path.write_text(yaml.safe_dump(l3), encoding="utf-8")
        registry = CapabilityRegistry(self.root)
        self.assertEqual(registry.snapshots.snapshots_dir, snapshots_dir.resolve())

    def test_map_reset_clears_object_checkpoint_and_rejects_active_writer(self):
        from fcntl import LOCK_EX, LOCK_NB, flock

        l3_path = self.configs / "L3_map_maintainer.yaml"
        l3 = yaml.safe_load(l3_path.read_text(encoding="utf-8"))
        maps = Path(self.tmp.name) / "maps"
        l3["maps"]["object_db"] = str(maps / "object.db")
        l3["maps"]["snapshot_db"] = str(maps / "snapshot.db")
        l3["maps"]["snapshots_dir"] = str(maps / "snapshots")
        checkpoint = maps / "object_map" / "checkpoint.sqlite3"
        l3["object_map"]["map_database"]["path"] = str(checkpoint)
        l3_path.write_text(yaml.safe_dump(l3), encoding="utf-8")
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"old checkpoint")
        registry = CapabilityRegistry(self.root)
        lock_path = maps / "object.db.writer.lock"
        with lock_path.open("a+b") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "Stop the L3 map daemon"):
                registry.reset_maps()
        self.assertTrue(checkpoint.exists())
        registry.reset_maps()
        self.assertFalse(checkpoint.exists())

    def test_dual_map_reset_config_and_cli_override(self):
        self.assertIs(load_config(self.root).l3["map_maintainer"]["reset_dual_map_on_start"], False)
        target = "falhv2.map_maintainer.object_map.maintainer.run_daemon"
        with patch(target, return_value=0) as daemon:
            self.assertEqual(map_daemon_main(["--config", str(self.root), "--reset-dual-map"]), 0)
            self.assertIs(daemon.call_args.args[0]["map_maintainer"]["reset_dual_map_on_start"], True)
            self.assertEqual(map_daemon_main(["--config", str(self.root), "--keep-dual-map"]), 0)
            self.assertIs(daemon.call_args.args[0]["map_maintainer"]["reset_dual_map_on_start"], False)
            self.assertEqual(map_daemon_main(["--config", str(self.root), "--reset-dual-map=true"]), 0)
            self.assertIs(daemon.call_args.args[0]["map_maintainer"]["reset_dual_map_on_start"], True)

        l3_path = self.configs / "L3_map_maintainer.yaml"
        l3 = yaml.safe_load(l3_path.read_text(encoding="utf-8"))
        l3["map_maintainer"]["reset_dual_map_on_start"] = True
        l3_path.write_text(yaml.safe_dump(l3), encoding="utf-8")
        with patch(target, return_value=0) as daemon:
            self.assertEqual(map_daemon_main(["--config", str(self.root)]), 0)
            self.assertIs(daemon.call_args.args[0]["map_maintainer"]["reset_dual_map_on_start"], True)
            self.assertEqual(map_daemon_main(["--config", str(self.root), "--keep-dual-map"]), 0)
            self.assertIs(daemon.call_args.args[0]["map_maintainer"]["reset_dual_map_on_start"], False)
            self.assertEqual(map_daemon_main(["--config", str(self.root), "--reset-dual-map=false"]), 0)
            self.assertIs(daemon.call_args.args[0]["map_maintainer"]["reset_dual_map_on_start"], False)


if __name__ == "__main__":
    unittest.main()
