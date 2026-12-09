"""Current object-box and snapshot-store ownership checks."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.fast_writer import reset_dual_map_storage


def box(object_id):
    return {"id": object_id, "corners_map": [
        [x, y, z] for x in (1.0, 1.2) for y in (1.0, 1.2) for z in (0.1, 0.3)
    ]}


class DualMapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.objects = ObjectMapStore(root / "object.db")
        self.snapshots = SnapshotMapStore(self.objects, root / "snapshot.db")

    def test_object_db_stores_only_box_map(self):
        self.objects.replace_boxes({"frame_id": 1, "timestamp_ns": 100,
                                    "boxes": [box(7)]}, map_id="room")
        saved = ObjectMapStore(self.objects.path).read_boxes()
        self.assertEqual(saved["boxes"], [box(7)])
        self.assertEqual(saved["revision"], 1)
        with sqlite3.connect(self.objects.path) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            columns = {r[1] for r in conn.execute("PRAGMA table_info(object_boxes)")}
        self.assertEqual(tables, {"object_meta", "object_boxes"})
        self.assertEqual(columns, {"object_id", "corners_map_json", "min_x", "min_y", "min_z",
                                   "max_x", "max_y", "max_z", "frame_id", "timestamp_ns"})

    def test_replace_boxes_replaces_complete_current_set(self):
        self.objects.replace_boxes({"frame_id": 1, "timestamp_ns": 1,
                                    "boxes": [box(1), box(2)]}, map_id="room")
        self.objects.replace_boxes({"frame_id": 2, "timestamp_ns": 2,
                                    "boxes": [box(2)]}, map_id="room")
        self.assertEqual([b["id"] for b in self.objects.read_boxes()["boxes"]], [2])
        self.assertEqual(self.objects.read_boxes()["revision"], 2)

    def test_snapshot_creation_does_not_touch_object_db(self):
        self.snapshots.ensure_initialized(map_id="room")
        self.assertFalse(self.objects.path.exists())
        self.assertTrue(self.snapshots.snapshot_path.exists())
        self.assertEqual(self.snapshots.get_world_summary()["object_count"], 0)

    def test_reset_also_clears_internal_object_checkpoint(self):
        checkpoint = self.objects.path.parent / "object_map" / "checkpoint.sqlite3"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"old internal state")
        reset_dual_map_storage(self.objects, self.snapshots, checkpoint)
        self.assertFalse(checkpoint.exists())

    def test_reset_recreates_independent_stores(self):
        self.objects.replace_boxes({"frame_id": 1, "timestamp_ns": 1,
                                    "boxes": [box(7)]}, map_id="room")
        self.snapshots.ensure_initialized(map_id="room")
        old = self.snapshots.snapshots_dir / "old.png"
        old.write_bytes(b"old")
        reset_dual_map_storage(self.objects, self.snapshots)
        self.assertFalse(old.exists())
        self.assertFalse(self.objects.path.exists())
        self.assertFalse(self.snapshots.snapshot_path.exists())


if __name__ == "__main__":
    unittest.main()
