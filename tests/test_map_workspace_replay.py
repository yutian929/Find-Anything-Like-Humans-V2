"""Regression coverage for replay ordering and safe map selection."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import msgpack

from falhv2.config import load_config
from falhv2.map_maintainer.replay import Replay, ReplayState
from falhv2.map_maintainer.session import prepare
from falhv2.map_maintainer.workspace import archive_default, maps_root, workspace_lock


def args(**overrides):
    return SimpleNamespace(**{**dict(source=None, map=None, new_map=None,
                                     replay_endpoint=None, replay_delivery=None), **overrides})


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict("os.environ", {"FALHV2_HOME": directory.name}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        self.config = Path(__file__).resolve().parents[1] / "configs/falhv2.yaml"

    def test_archive_moves_legacy_map_bundle_and_routes_default_to_active(self):
        raw = load_config(self.config, select_maps=False)
        items = ("object.db", "snapshot.db", "snapshot.db-wal", "snapshots/plan/a.jpg",
                 "object_map/checkpoint.sqlite3", "object_map/evidence/c.jpg")
        for item in items:
            path = maps_root() / item
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(item)
        with workspace_lock():
            archive_default(raw.l3, "room-a")
        live = load_config(self.config)
        self.assertEqual(Path(live.l3["maps"]["object_db"]), maps_root() / "active/object.db")
        archive = load_config(self.config, session={"map": "room-a"})
        for item in items:
            self.assertEqual((maps_root() / "archives/room-a" / item).read_text(), item)
            self.assertFalse((maps_root() / item).exists())
        self.assertEqual(Path(archive.l3["object_map"]["map_database"]["path"]),
                         maps_root() / "archives/room-a/object_map/checkpoint.sqlite3")

    def test_empty_start_archives_active_and_keeps_existing_named_maps(self):
        raw = load_config(self.config, select_maps=False)
        prepare(raw, args(new_map="separate"))
        with workspace_lock():
            prepare(raw, args(map="empty"))
            active = maps_root() / "active"
            (active / "object.db").write_text("current")
            prepare(raw, args(map="empty"))
        self.assertFalse((active / "object.db").exists())
        archived = list((maps_root() / "archives").glob("auto-*/object.db"))
        self.assertEqual([path.read_text() for path in archived], ["current"])
        self.assertTrue((maps_root() / "archives/separate").is_dir())

    def test_new_map_reopen_and_replay_endpoint_isolation(self):
        raw = load_config(self.config, select_maps=False)
        with self.assertRaisesRegex(ValueError, "requires"):
            prepare(raw, args(source="replay"))
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            prepare(raw, args(map="trial"))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            prepare(raw, args(source="replay", new_map="trial", replay_endpoint=raw.l2["stream_endpoint"]))
        self.assertFalse((maps_root() / "archives/trial").exists())
        new = prepare(raw, args(new_map="trial", source="replay"))
        old = prepare(raw, args(map="trial", source="replay"))
        self.assertEqual(new, old)
        with self.assertRaises(FileExistsError):
            prepare(raw, args(new_map="trial"))
        default = load_config(self.config, use_session=False)
        self.assertEqual(default.l3["maps"]["object_db"], "./data/maps/object.db")


class ReplayTest(unittest.TestCase):
    def test_acknowledged_replay_checks_resume_and_flushes_before_end(self):
        stamp = 10
        algorithm = Mock()
        algorithm.progress = SimpleNamespace(pose_map_id="test-map", stamp_ns=stamp)
        algorithm.process_frame.return_value = {"boxes": [], "frame_id": 2, "timestamp_ns": stamp + 1}
        objects = Mock()
        objects.read_boxes.return_value = {"map_id": "test-map", "boxes": []}
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        state = ReplayState(Path(directory.name) / "replay.json")
        snapshots = Mock()
        snapshots.list_anchor_views.return_value = []
        replay = Replay(algorithm, objects, snapshots, {}, state)

        def message(topic, sequence, **fields):
            return [topic, msgpack.packb(dict(replay_version=1, replay_session="test",
                                              replay_sequence=sequence, **fields), use_bin_type=True)]

        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

        def frame(seq, time):
            return message(
                b"rgbd.pose", seq, type="rgbd_pose", version=2, pose_valid=True, map_id="test-map",
                timestamp_ns=time, frame_id=2, width=1, height=1, depth_scale_m=.001,
                color_intr=dict(fx=1, fy=1, ppx=0, ppy=0), T_map_camera=identity, T_map_base=identity,
            ) + [b"\x00" * 3, b"\x01\x00"]

        replay.receive(message(b"replay.control", 0, event="start", map_id="test-map"), True)
        with self.assertRaisesRegex(ValueError, "newer"):
            replay.receive(frame(1, stamp), True)
        algorithm.process_frame.assert_not_called()
        replay.receive(frame(2, stamp + 1), True)
        reply, done = replay.receive(message(b"replay.control", 3, event="end",
                                             frames=1, grids=0, last_frame_ns=stamp + 1), True)
        self.assertTrue(done and reply["ok"])
        algorithm.flush_checkpoint.assert_called_once()
        self.assertEqual(state.data["status"], "complete")
        self.assertEqual(state.data["pose"]["timestamp_ns"], stamp + 1)
