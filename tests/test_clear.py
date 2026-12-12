"""Destructive clear is tested only against an isolated runtime root."""
from __future__ import annotations

import os
import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from falhv2.clear import main, targets


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "falhv2.yaml"


class ClearTests(unittest.TestCase):
    def test_clear_removes_generated_state_but_preserves_robot_and_backups(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FALHV2_HOME": directory}):
            root = Path(directory)
            removed = [
                "data/maps/object.db", "data/maps/snapshot.db-wal",
                "data/maps/snapshots/photo.jpg", "data/maps/object_map/checkpoint.sqlite3",
                "data/instance_mapping/live_test/map.sqlite3",
                "outputs/anchor_plan/plan.json", ".run/map-daemon.log", ".run/api-serve.log", ".run/api-serve.pid",
            ]
            kept = [".run/robot-adapter.log", ".run/manual-backup/map.sqlite3",
                    "data/preset_vectors/reference.bin"]
            for relative in removed + kept:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test", encoding="utf-8")
            self.assertEqual(main(["--config", str(CONFIG), "--execute"]), 0)
            for relative in removed:
                self.assertFalse((root / relative).exists(), relative)
            for relative in kept:
                self.assertTrue((root / relative).exists(), relative)

    def test_external_output_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FALHV2_HOME": directory}):
            from falhv2.clear import load_config
            config = load_config(CONFIG)
            config.runtime["outputs_dir"] = "/tmp/outside-falhv2"
            with patch("falhv2.clear.load_config", return_value=config):
                with self.assertRaisesRegex(ValueError, "outside the FALHv2 runtime root"):
                    targets(CONFIG)

    def test_active_writer_lock_prevents_deletion(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FALHV2_HOME": directory}):
            root = Path(directory)
            database = root / "data/maps/object.db"
            database.parent.mkdir(parents=True)
            database.write_text("keep", encoding="utf-8")
            lock_path = database.with_name("object.db.writer.lock")
            with lock_path.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    main(["--config", str(CONFIG), "--execute"])
            self.assertTrue(database.exists())


if __name__ == "__main__":
    unittest.main()
