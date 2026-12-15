"""Parallel L3 workers use independent L2 subscriptions and map stores."""
from __future__ import annotations

import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from dataclasses import asdict
from unittest.mock import Mock, patch
import numpy as np

from falhv2.map_maintainer.object_map.maintainer import run_daemon
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.online import _snapshot_loop, run_parallel_map_daemon
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.models import CameraIntrinsics, RGBDFrame, pose_2d_to_matrix
from falhv2.robot_adapter.models import GridData
from falhv2.capabilities.anchor_planning.service import plan_anchors_from_live


class ExampleAlgorithm:
    """Test fixture for the TODO object-map plugin contract, not a real detector."""

    def process_frame(self, frame, grid, previous_objects):
        return {"frame_id": frame.frame_id, "timestamp_ns": frame.timestamp_ns,
                "boxes": [{"id": 1, "corners_map": [
                    [x, y, z] for x in (1.0, 1.2) for y in (1.0, 1.2) for z in (0.1, 0.3)
                ]}]}


class ParallelL3Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.object_path = self.root / "object.db"
        self.snapshot_path = self.root / "snapshot.db"
        self.snapshots_dir = self.root / "snapshots"
        self.endpoint = "ipc://" + str(self.root / "stream.ipc")
        self.cfg = {
            "maps": {"object_db": str(self.object_path), "snapshot_db": str(self.snapshot_path),
                     "snapshots_dir": str(self.snapshots_dir)},
            "robot_adapter": {"stream_endpoint": self.endpoint, "rpc_endpoint": "ipc:///tmp/not-used.ipc"},
            "map_maintainer": {"reset_dual_map_on_start": False,
                               "object_algorithm_factory": None, "max_frames": 3},
            "snapshot_maintainer": {},
        }

    def test_missing_algorithm_fails_before_destructive_reset(self):
        self.object_path.write_bytes(b"keep object db")
        self.snapshot_path.write_bytes(b"keep snapshot db")
        self.cfg["map_maintainer"]["reset_dual_map_on_start"] = True
        with self.assertRaisesRegex(RuntimeError, "algorithm is TODO"):
            run_daemon(self.cfg)
        self.assertEqual(self.object_path.read_bytes(), b"keep object db")
        self.assertEqual(self.snapshot_path.read_bytes(), b"keep snapshot db")

    def test_independent_workers_update_both_maps(self):
        objects = ObjectMapStore(self.object_path)
        snapshots = SnapshotMapStore(objects, self.snapshot_path, self.snapshots_dir)
        objects.ensure_initialized(map_id="mock")
        snapshots.ensure_initialized(map_id="mock")
        snapshots.publish_anchor_plan({"anchor_count": 1, "photo_count": 1,
            "anchors": [{"station_index": 0, "position": [0.0, 0.0],
                         "observations": [{"yaw_index": 0, "yaw_rad": 0.0,
                                           "object_ids": []}]}]},
            grid_revision_used=0, object_revision_used=0, map_id="mock")
        adapter = MockRobotAdapter({"stream_endpoint": self.endpoint})
        adapter.start()
        try:
            self.assertEqual(run_parallel_map_daemon(self.cfg, ExampleAlgorithm()), 0)
        finally:
            adapter.stop()
        self.assertEqual(len(objects.read_boxes()["boxes"]), 1)
        self.assertEqual(snapshots.list_anchor_views()[0]["status"], "fresh")
        with sqlite3.connect(self.snapshot_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 2)
        with sqlite3.connect(self.object_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM object_boxes").fetchone()[0], 1)

    def test_slow_object_mapping_consumes_the_latest_frame(self):
        class SlowAlgorithm(ExampleAlgorithm):
            def __init__(self):
                self.timestamps = []
                self.overwritten = []

            def report_input_overwrites(self, count):
                self.overwritten.append(count)

            def process_frame(self, frame, grid, previous_objects):
                self.timestamps.append(frame.timestamp_ns)
                if len(self.timestamps) == 1:
                    time.sleep(1.8)
                return super().process_frame(frame, grid, previous_objects)

        algorithm = SlowAlgorithm()
        self.cfg["map_maintainer"]["max_frames"] = 2
        adapter = MockRobotAdapter({"stream_endpoint": self.endpoint})
        adapter.start()
        try:
            self.assertEqual(run_parallel_map_daemon(self.cfg, algorithm), 0)
        finally:
            adapter.stop()
        self.assertEqual(algorithm.overwritten[0], 0)
        self.assertGreaterEqual(algorithm.overwritten[1], 1)
        self.assertGreaterEqual(algorithm.timestamps[1] - algorithm.timestamps[0], 1_000_000_000)

    def test_runtime_reset_recreates_both_maps_and_snapshot_files(self):
        self.object_path.write_bytes(b"old object db")
        self.snapshot_path.write_bytes(b"old snapshot db")
        self.snapshots_dir.mkdir()
        old_file = self.snapshots_dir / "old.png"
        old_file.write_bytes(b"old snapshot")
        self.cfg["map_maintainer"]["reset_dual_map_on_start"] = True
        adapter = MockRobotAdapter({"stream_endpoint": self.endpoint})
        adapter.start()
        try:
            self.assertEqual(run_parallel_map_daemon(self.cfg, ExampleAlgorithm()), 0)
        finally:
            adapter.stop()
        self.assertFalse(old_file.exists())
        self.assertEqual(len(ObjectMapStore(self.object_path).read_boxes()["boxes"]), 1)
        with sqlite3.connect(self.snapshot_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 0)

    def test_idle_snapshot_worker_decodes_only_after_a_plan_appears(self):
        stop = threading.Event()
        store = Mock()
        store.anchor_plan_change_token.side_effect = [None, (1, 2, 3), (1, 2, 3)]
        store.list_anchor_views.side_effect = [[], [{"position": [0., 0.], "yaw_rad": 0.,
                                                    "station_index": 0, "yaw_index": 0}]]
        def receive(_socket):
            if store.list_anchor_views.call_count:
                stop.set()
            return [b"rgbd.pose"]
        with patch("falhv2.map_maintainer.online._subscribe"), \
                patch("falhv2.map_maintainer.online.receive_stream_parts", side_effect=receive), \
                patch("falhv2.map_maintainer.online.decode_rgbd_pose") as decode:
            decode.return_value.T_map_base = np.eye(4)
            _snapshot_loop(self.endpoint, store, {}, stop, None)
        decode.assert_called_once()
        store.record_snapshot.assert_called_once()

    def test_matching_moving_frame_refreshes_snapshot(self):
        objects = ObjectMapStore(self.object_path)
        snapshots = SnapshotMapStore(objects, self.snapshot_path, self.snapshots_dir)
        objects.ensure_initialized(map_id="mock")
        snapshots.ensure_initialized(map_id="mock")
        plan = lambda ids: {"anchor_count": 1, "photo_count": 1,
            "anchors": [{"station_index": 0, "position": [0.0, 0.0],
                         "observations": [{"yaw_index": 0, "yaw_rad": 0.0,
                                           "object_ids": ids}]}]}
        snapshots.publish_anchor_plan(plan([]), grid_revision_used=0,
                                      object_revision_used=0, map_id="mock")
        snapshots.plan_change_path.unlink()  # Confirm the next frame reloads the plan.
        maintainer = SnapshotMaintainer({}, snapshots)
        def frame(i, x=0.0):
            pose = pose_2d_to_matrix(x, 0, 0)
            return RGBDFrame(i, i * 1_000_000_000,
                np.zeros((2, 2, 3), dtype=np.uint8), np.ones((2, 2), dtype=np.float32),
                CameraIntrinsics(2, 2, 1, 1, 1, 1), pose, pose, map_id="mock",
                linear_speed_mps=0.30, angular_speed_rps=0.20)
        maintainer.on_frame(frame(1, x=0.20))
        self.assertEqual(snapshots.list_anchor_views()[0]["status"], "unvisited")
        with patch.object(snapshots, "list_anchor_views", wraps=snapshots.list_anchor_views) as read_views:
            maintainer.on_frame(frame(2))
            self.assertEqual(read_views.call_count, 0)
        self.assertEqual(snapshots.list_anchor_views()[0]["status"], "fresh")
        objects.replace_boxes(ExampleAlgorithm().process_frame(frame(3), None, []), map_id="mock")
        maintainer.on_frame(frame(3))
        self.assertEqual(snapshots.list_anchor_views()[0]["status"], "fresh")
        with sqlite3.connect(self.snapshot_path) as conn:
            self.assertEqual(conn.execute(
                "SELECT timestamp_ns FROM snapshots WHERE slot='last'"
            ).fetchone()[0], 3_000_000_000)
        snapshots.publish_anchor_plan(plan(["global-1"]), grid_revision_used=0,
                                      object_revision_used=1, map_id="mock")
        self.assertEqual(snapshots.list_anchor_views()[0]["status"], "stale")
        with patch.object(snapshots, "list_anchor_views", wraps=snapshots.list_anchor_views) as read_views:
            maintainer.on_frame(frame(4))
            maintainer.on_frame(frame(5))
            self.assertEqual(read_views.call_count, 1)
        self.assertEqual(snapshots.list_anchor_views()[0]["status"], "fresh")
        with sqlite3.connect(self.snapshot_path) as conn:
            self.assertEqual(conn.execute(
                "SELECT timestamp_ns FROM snapshots WHERE slot='last'"
            ).fetchone()[0], 5_000_000_000)
        snapshots.reset_snapshots()
        with patch.object(snapshots, "list_anchor_views", wraps=snapshots.list_anchor_views) as read_views:
            maintainer.on_frame(frame(6))
            self.assertEqual(read_views.call_count, 1)
        self.assertEqual(snapshots.list_anchor_views(), [])

    def test_l4_can_plan_before_object_map_exists(self):
        grid = GridData.from_ros_occupancy_grid([0] * 4, 2, 2, 1.0, 0, 0, map_id="mock")
        client = Mock()
        client.get_occupancy_grid.return_value = asdict(grid)
        result = {"status": "ok", "anchor_count": 0, "photo_count": 0, "anchors": [],
                  "coverage_fraction": 1.0, "covered_object_ids": [],
                  "uncovered_object_ids": [], "optimality": {}}
        with patch("falhv2.capabilities.anchor_planning.service.run_planner",
                   return_value=(result, [], [], [])) as planner:
            plan_anchors_from_live(self.object_path, snapshot_db_path=self.snapshot_path,
                snapshots_dir=self.snapshots_dir, robot_config={}, camera_config={},
                robot_client=client, export_artifacts=False)
        self.assertEqual(planner.call_args.args[0]["objects"], [])
        self.assertFalse(self.object_path.exists())
        self.assertTrue(self.snapshot_path.exists())

    def test_l4_replan_uses_current_l2_grid_and_camera_without_db_copy(self):
        objects = ObjectMapStore(self.object_path)
        objects.replace_boxes({"frame_id": 1, "timestamp_ns": 1,
            "boxes": [{"id": 1, "corners_map": [
                [x, y, z] for x in (1.0, 1.2) for y in (1.0, 1.2) for z in (0.1, 0.3)
            ]}]}, map_id="mock")
        grid = GridData.from_ros_occupancy_grid([100, 0, 0, 0], 2, 2, 1.0, 0, 0, map_id="mock")
        l2_camera = {"camera": {"fx": 222}, "mount": {}, "observation_quality": {}}
        client = Mock()
        client.get_occupancy_grid.return_value = asdict(grid)
        result = {"status": "ok", "anchor_count": 0, "photo_count": 0, "anchors": [],
                  "coverage_fraction": 1.0, "covered_object_ids": [],
                  "uncovered_object_ids": [], "optimality": {}}
        with patch("falhv2.capabilities.anchor_planning.service.run_planner",
                   return_value=(result, [], [], [])) as planner:
            plan_anchors_from_live(self.object_path, snapshot_db_path=self.snapshot_path,
                snapshots_dir=self.snapshots_dir, robot_config={}, camera_config=l2_camera,
                robot_client=client, export_artifacts=False)
        client.get_occupancy_grid.assert_called_once()
        self.assertEqual(planner.call_args.args[0]["grid"], grid.to_scene_grid())
        self.assertEqual(planner.call_args.args[0]["objects"][0]["id"], "global-1")
        effective = planner.call_args.args[2]
        self.assertEqual(effective["camera"], l2_camera["camera"])
        self.assertEqual(effective["mount"], l2_camera["mount"])
        self.assertEqual(l2_camera["observation_quality"], {})
        self.assertEqual(effective["observation_quality"]["max_distance_m"], 3.0)
        self.assertEqual(result["grid_sha256"], grid.content_sha256)
        self.assertEqual(result["grid_geometry"], grid.geometry())
        self.assertEqual(result["camera_config"], effective)
        with sqlite3.connect(self.object_path) as conn:
            self.assertEqual({row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")},
                {"object_meta", "object_boxes"})
