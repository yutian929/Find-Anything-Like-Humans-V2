"""Durability and ownership checks for the split map stores."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
import numpy as np

from falhv2.robot_adapter.models import CameraIntrinsics, GridData, RGBDFrame, pose_2d_to_matrix
from falhv2.map_maintainer.storage.sqlite_common import _calibration_compatible
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.fast_writer import MapWriter


def corners():
    return [[x, y, z] for x in (1.0, 1.2) for y in (1.0, 1.2) for z in (0.1, 0.3)]


class DualMapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.objects = ObjectMapStore(root / "object.db")
        self.snapshots = SnapshotMapStore(self.objects, root / "snapshot.db")

    def test_startup_reset_recreates_both_maps_and_removes_snapshot_files(self):
        self.snapshots.ensure_initialized(map_id="room")
        self.objects.publish_instances({"frame_id": 1, "timestamp_ns": 1,
            "globals": [{"id": 7, "state": "present", "corners": corners()}]}, map_id="room")
        plan = {"anchor_count": 0, "photo_count": 0, "anchors": []}
        self.snapshots.publish_anchor_plan(plan, grid_revision_used=0,
                                           instance_revision_used=1, map_id="room")
        old_file = self.snapshots.snapshots_dir / "old" / "rgb.png"
        old_file.parent.mkdir(parents=True)
        old_file.write_bytes(b"old snapshot")

        writer = MapWriter(self.objects, self.snapshots, map_id="room",
                           reset_dual_map_on_start=True)
        writer.close()

        self.assertFalse(old_file.exists())
        with sqlite3.connect(self.objects.path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM global_instances").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM object_events").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM world_meta").fetchone()[0], 1)
        with sqlite3.connect(self.snapshots.snapshot_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM anchor_plan_meta").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM anchor_views").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM snapshot_meta").fetchone()[0], 1)

    def test_object_changes_do_not_stale_snapshots(self):
        self.snapshots.ensure_initialized(map_id="room")
        self.objects.ensure_initialized(map_id="room")
        with sqlite3.connect(self.objects.path) as conn:
            object_tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with sqlite3.connect(self.snapshots.snapshot_path) as conn:
            snapshot_tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("global_instances", object_tables)
        self.assertNotIn("anchor_views", object_tables)
        self.assertIn("anchor_views", snapshot_tables)
        self.assertNotIn("global_instances", snapshot_tables)

        grid = GridData.from_ros_occupancy_grid(data=[0] * 100, width=10, height=10,
                                                 resolution=0.1, origin_x=0, origin_y=0, map_id="room")
        self.objects.upsert_grid(grid)
        self.objects.publish_instances({"frame_id": 1, "timestamp_ns": 1,
            "globals": [{"id": 1, "state": "present", "corners": corners()}]}, map_id="room")
        plan = {"map_sha256": "scene-a", "camera_sha256": "cam-a", "robot_sha256": "bot-a",
                "anchor_count": 1, "photo_count": 1, "anchors": [{"station_index": 0,
                "position": [0.5, 0.5], "observations": [{"yaw_index": 0,
                "yaw_rad": 0.0, "object_ids": ["global-1"]}]}]}
        self.snapshots.publish_anchor_plan(plan, grid_revision_used=1, instance_revision_used=1, map_id="room")
        with sqlite3.connect(self.snapshots.snapshot_path) as conn:
            conn.execute("UPDATE anchor_views SET status='fresh'")
        # A second object changes the world while no snapshot consumer is running.
        self.objects.publish_instances({"frame_id": 2, "timestamp_ns": 2,
            "globals": [{"id": 1, "state": "present", "corners": corners()},
                        {"id": 2, "state": "present", "corners": corners()}]}, map_id="room")
        with self.assertRaises(RuntimeError):
            self.snapshots.publish_anchor_plan(plan, grid_revision_used=1,
                                        instance_revision_used=1, map_id="room")
        reopened = SnapshotMapStore(ObjectMapStore(self.objects.path), self.snapshots.snapshot_path)
        self.assertEqual(reopened.list_anchor_views()[0]["status"], "fresh")
        reopened.validate_active_plan(live_map_id="room", live_grid_sha256=grid.content_sha256)
        with self.assertRaises(ValueError):
            reopened.validate_active_plan(live_map_id="other")

    def test_snapshot_initialization_does_not_touch_object_map(self):
        self.snapshots.ensure_initialized(map_id="room")
        self.assertTrue(self.snapshots.snapshot_path.exists())
        self.assertFalse(self.objects.path.exists())

    def test_saved_objects_are_available_for_new_algorithm(self):
        self.objects.publish_instances({"frame_id": 1, "timestamp_ns": 1,
            "globals": [{"id": 7, "state": "present", "corners": corners()}]}, map_id="room")
        saved = ObjectMapStore(self.objects.path).list_instances()
        self.assertEqual([item["id"] for item in saved], [7])
        self.assertEqual(saved[0]["state"], "present")
        self.assertEqual(len(saved[0]["corners"]), 8)

    def test_plan_allows_frame_jitter_but_rejects_material_motion(self):
        self.snapshots.ensure_initialized(map_id="room")
        self.objects.upsert_grid(GridData.from_ros_occupancy_grid(
            data=[0] * 4, width=2, height=2, resolution=1,
            origin_x=0, origin_y=0, map_id="room"))
        self.objects.publish_instances({"frame_id": 1, "timestamp_ns": 1,
            "globals": [{"id": 1, "state": "present", "corners": corners()}]}, map_id="room")
        source = self.objects.read_planning_inputs()
        jitter = [[x + 0.02, y, z] for x, y, z in corners()]
        self.objects.publish_instances({"frame_id": 2, "timestamp_ns": 2,
            "globals": [{"id": 1, "state": "present", "corners": jitter}]}, map_id="room")
        plan = {"map_sha256": "scene", "grid_sha256": "grid", "anchors": [],
                "anchor_count": 0, "photo_count": 0}
        self.snapshots.publish_anchor_plan(plan, grid_revision_used=source["grid_revision"],
            instance_revision_used=source["instance_revision"], map_id="room",
            source_scene=source["scene"])
        moved = [[x + 0.3, y, z] for x, y, z in corners()]
        self.objects.publish_instances({"frame_id": 3, "timestamp_ns": 3,
            "globals": [{"id": 1, "state": "present", "corners": moved}]}, map_id="room")
        with self.assertRaisesRegex(RuntimeError, "materially"):
            self.snapshots.publish_anchor_plan(plan, grid_revision_used=source["grid_revision"],
                instance_revision_used=source["instance_revision"], map_id="room",
                source_scene=source["scene"])

    def test_snapshot_files_are_in_snapshot_map_and_survive_restart(self):
        self.objects.ensure_initialized(map_id="room")
        self.snapshots.ensure_initialized(map_id="room")
        plan = {"map_sha256": "scene-a", "camera_config": {"camera": {}, "mount": {}},
                "robot_sha256": "bot-a", "anchor_count": 1, "photo_count": 1,
                "anchors": [{"station_index": 0, "position": [0.5, 0.5],
                             "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": []}]}]}
        self.snapshots.publish_anchor_plan(plan, grid_revision_used=0, instance_revision_used=0, map_id="room")
        intr = CameraIntrinsics(8, 6, 5, 5, 4, 3)
        frame = RGBDFrame(1, 1000, np.zeros((6, 8, 3), dtype=np.uint8),
                          np.ones((6, 8), dtype=np.float32), intr, np.eye(4),
                          T_map_base=pose_2d_to_matrix(0.5, 0.5, 0), map_id="room")
        self.assertEqual(self.snapshots.record_snapshot(0, 0, "visit-one", frame), "first")
        reopened = SnapshotMapStore(ObjectMapStore(self.objects.path), self.snapshots.snapshot_path)
        with reopened.pin_snapshots_for_search() as (_, _, latest, history):
            self.assertEqual(len(latest), 1)
            self.assertEqual(len(history), 0)
            self.assertEqual(latest[0]["meta"]["visit_id"], "visit-one")

    def test_calibration_jitter_tolerance(self):
        old = {"camera": {"width": 640, "height": 480, "fx": 368.4, "fy": 368.3,
                          "cx": 318.2, "cy": 244.3},
               "mount": {"position_in_base_m": [0.055, -0.075, 1.393],
                         "roll_deg": 0.63, "pitch_deg": 23.465, "yaw_deg": -0.92}}
        jittered = {"camera": dict(old["camera"]), "mount": dict(old["mount"])}
        jittered["mount"]["pitch_deg"] += 0.004
        jittered["mount"]["position_in_base_m"] = [0.05495, -0.075, 1.3923]
        self.assertTrue(_calibration_compatible(old, jittered))
        jittered["mount"]["pitch_deg"] += 2
        self.assertFalse(_calibration_compatible(old, jittered))


if __name__ == "__main__":
    unittest.main()
