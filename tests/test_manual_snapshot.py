"""Manual anchor capture via a temporary snapshot.db and synchronized L2 frames."""
from contextlib import closing, redirect_stdout
from dataclasses import replace
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import zmq

from falhv2.cli import main
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.robot_adapter.models import CameraIntrinsics, RGBDFrame, pose_2d_to_matrix
from falhv2.robot_adapter.stream import capture_rgbd_pose


def frame(i, x=0., yaw=0.):
    base = pose_2d_to_matrix(x, 1., math.radians(yaw))
    camera = base @ pose_2d_to_matrix(.1, 0., 0., 1.)
    return RGBDFrame(i, i, np.full((3, 4, 3), i, np.uint8), np.ones((3, 4), np.float32),
                     CameraIntrinsics(4, 3, 3, 3, 2, 1), camera, base, map_id="room")


class ManualSnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.db = SnapshotMapStore(ObjectMapStore(root / "object.db"), root / "snapshot.db")
        self.grid = {"map_id": "room", "content_sha256": "grid", "revision": 7}

    def snap(self, *args, **kwargs):
        return self.db.record_manual_snapshot(frame(*args), self.grid, **kwargs)

    def test_empty_plan_reuse_wraparound_and_multiple_headings(self):
        worker = SnapshotMaintainer({}, self.db)
        self.assertFalse(worker.has_views())
        self.assertEqual(self.snap(1, 0, 179)["action"], "new_station")
        self.assertTrue(worker.has_views())
        token = self.db.anchor_plan_change_token()
        second = self.snap(2, .18, -179)
        self.assertEqual((second["action"], second["slot"]), ("refresh", "last"))
        self.assertEqual(self.db.anchor_plan_change_token(), token)
        self.assertEqual(self.snap(3, .19, -175, yaw_tol_deg=3)["action"], "new_yaw")
        self.assertNotEqual(self.db.anchor_plan_change_token(), token)
        self.assertEqual(self.db.get_world_summary()["anchor_plan"],
                         {"anchor_count": 1, "photo_count": 2, "plan_revision": 2})
        self.assertFalse(self.db.objects.path.exists())
        self.db.validate_active_plan(live_map_id="room", live_grid_sha256="grid")
        with self.db.pin_snapshots_for_search() as (plan, views, latest, history):
            self.assertEqual(plan["plan_revision"], 2)
            self.assertEqual([v["position"] for v in views], [[0., 1.], [0., 1.]])
            self.assertEqual([v["meta"]["frame_id"] for v in latest + history], [2, 3, 1])
            self.assertAlmostEqual(latest[1]["meta"]["T_map_base"][0][3], .19)
            np.testing.assert_allclose(latest[1]["meta"]["T_map_camera"], frame(3, .19, -175).T_map_camera)
            np.testing.assert_array_equal(np.load(latest[1]["pinned_dir"] / "depth_m.npy"), frame(3).depth_m)

    def test_nearest_station_before_heading_and_explicit_overrides(self):
        self.snap(1)
        self.snap(2, .4, 90)
        near = self.snap(3, .24)
        self.assertEqual((near["action"], near["station_index"]), ("new_yaw", 1))
        self.assertEqual(self.snap(4, .24, station=0)["station_index"], 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.snap(5, .26, station=0)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            self.snap(6, 0, station=42)
        self.assertEqual(self.snap(7, .4, 90, new_station=True)["station_index"], 2)
        self.assertEqual(self.snap(8, .1, radius_m=.05)["station_index"], 3)

    def test_planner_metadata_old_photos_and_l3_reload(self):
        plan = {"grid_sha256": "grid", "robot_sha256": "robot", "covered_object_ids": ["cup"],
                "anchors": [{"station_index": 73, "position": [0., 1.], "region_id": 9,
                             "observations": [{"yaw_index": 5, "yaw_rad": math.tau, "object_ids": ["cup"]}]}]}
        self.db.publish_anchor_plan(plan, grid_revision_used=7, object_revision_used=42, map_id="room")
        worker = SnapshotMaintainer({}, self.db)
        worker.on_frame(frame(1))
        original = self.db.snapshot_rgb_path(73, 5, "first")
        self.assertEqual(self.snap(1)["slot"], "first")
        self.assertEqual(len(self.db.list_snapshot_images()), 1)
        self.assertEqual(self.snap(2, .12, 90)["yaw_index"], 6)
        worker.on_frame(frame(3, 0, 90))
        self.assertEqual(self.db.snapshot_rgb_path(73, 5, "first"), original)
        self.assertTrue(original.is_file())
        views = self.db.list_anchor_views("fresh")
        self.assertEqual(views[0]["expected_object_ids"], ["cup"])
        self.assertEqual((views[1]["region_id"], views[1]["last_captured_ns"]), (9, 3))
        with closing(self.db._connect_ro()) as c:
            row = c.execute("SELECT * FROM anchor_plan_meta").fetchone()
            self.assertEqual(row["object_revision_used"], 42)
            self.assertEqual(hashlib.sha256(row["plan_json"].encode()).hexdigest(), row["plan_sha256"])
            saved = json.loads(row["plan_json"])
            self.assertEqual(saved["robot_sha256"], "robot")
            self.assertEqual(len(saved["anchors"][0]["observations"]), 2)
        self.assertEqual(len(self.db.list_snapshot_images()), 3)

    def test_rejected_inputs_and_dry_run_do_not_add_photos(self):
        self.assertEqual(self.snap(1, dry_run=True)["status"], "dry_run")
        for opts in (dict(radius_m=-.1), dict(yaw_tol_deg=181), dict(radius_m=math.nan),
                     dict(yaw_tol_deg=math.inf)):
            with self.assertRaises(ValueError):
                self.snap(1, **opts)
        for bad in (replace(frame(1), T_map_base=None), replace(frame(1), map_id="other"),
                    replace(frame(1), depth_m=np.zeros((3, 4)))):
            with self.assertRaises(ValueError):
                self.db.record_manual_snapshot(bad, self.grid)
        self.assertFalse(self.db.snapshot_path.exists())
        self.snap(2)
        token = self.db.anchor_plan_change_token()
        self.assertEqual(self.snap(3, 0, 90, dry_run=True)["action"], "new_yaw")
        with self.assertRaisesRegex(RuntimeError, "stale_frame"):
            self.snap(1)
        with self.assertRaisesRegex(ValueError, "grid changed"):
            self.db.record_manual_snapshot(frame(4), {**self.grid, "content_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "different SLAM map"):
            self.db.record_manual_snapshot(replace(frame(5), map_id="other"), {**self.grid, "map_id": "other"})
        self.assertEqual(self.db.anchor_plan_change_token(), token)
        self.assertEqual(len(self.db.list_snapshot_images()), 1)

    def test_failed_insert_rolls_back_plan_and_files(self):
        self.snap(1)
        token = self.db.anchor_plan_change_token()
        with closing(self.db._connect_rw()) as c:
            c.execute("""CREATE TRIGGER fail BEFORE INSERT ON snapshots BEGIN
                         SELECT RAISE(ABORT, 'injected failure'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected failure"):
            self.snap(2, .1, 90)
        self.assertEqual(self.db.anchor_plan_change_token(), token)
        self.assertEqual(self.db.get_world_summary()["anchor_plan"],
                         {"anchor_count": 1, "photo_count": 1, "plan_revision": 1})
        self.assertEqual(len(self.db.list_anchor_views()), 1)
        self.assertEqual(len(list(self.db.snapshots_dir.rglob("rgb.png"))), 1)

    def test_replan_during_encoding_does_not_add_a_dangling_view(self):
        self.snap(1)
        save = self.db._save_snapshot

        def replan(*args, **kwargs):
            self.db.publish_anchor_plan({"anchors": [], "grid_sha256": "grid"},
                                        grid_revision_used=7, object_revision_used=0, map_id="room")
            return save(*args, **kwargs)

        with patch.object(self.db, "_save_snapshot", side_effect=replan), self.assertRaisesRegex(RuntimeError, "changed"):
            self.snap(2, 0, 90)
        self.assertEqual(self.db.list_anchor_views(), [])
        self.assertEqual(self.db.list_snapshot_images(), [])
        self.assertFalse(list(self.db.snapshots_dir.rglob("rgb.png")))

    def test_cli_never_moves_and_rejects_replay(self):
        reg = Mock(replaying=False, snapshots=self.db)
        reg.robot_client.get_occupancy_grid.return_value = self.grid
        output = StringIO()
        with patch("falhv2.capabilities.CapabilityRegistry", return_value=reg), redirect_stdout(output), \
                patch("falhv2.robot_adapter.stream.capture_rgbd_pose", return_value=(frame(1), {}, None)) as capture:
            self.assertEqual(main(["snap", "--radius-m", ".4", "--frame-timeout-s", "3"]), 0)
            self.assertEqual(json.loads(output.getvalue())["action"], "new_station")
            self.assertEqual(capture.call_args.kwargs["timeout_s"], 3)
            capture.side_effect = TimeoutError("no frame")
            self.assertEqual(main(["snap"]), 1)
            reg.replaying = True
            self.assertEqual(main(["snap"]), 1)
            self.assertEqual(capture.call_count, 2)
        self.assertEqual(len(self.db.list_anchor_views()), 1)
        reg.robot_client.navigate_to_pose.assert_not_called()
        reg.robot_client.move_relative.assert_not_called()

    def test_delay_excludes_frames_exposed_before_request(self):
        requested = time.time_ns()
        old = replace(frame(1), timestamp_ns=requested - 1)
        current = replace(frame(2), timestamp_ns=requested)
        with patch("falhv2.robot_adapter.stream.time.time_ns", return_value=requested), \
                patch("falhv2.robot_adapter.stream.zmq.Context.instance") as context, \
                patch("falhv2.robot_adapter.stream.decode_rgbd_pose", side_effect=[old, current]):
            socket = context.return_value.socket.return_value.__enter__.return_value
            parts = [b"rgbd.pose", b"\x80", b"", bytes(24)]
            socket.recv_multipart.side_effect = [parts, zmq.Again(), parts, zmq.Again()]
            result, _, _ = capture_rgbd_pose({"max_frame_age_ms": 2500, "max_future_ms": 100, "stream_endpoint": ""})
            self.assertEqual(result.frame_id, 2)
            self.assertEqual(socket.poll.call_count, 2)

    def test_list_only_one_station(self):
        self.snap(1)
        self.snap(2, 0, 90)
        self.snap(3, 2)
        reg = Mock()
        reg.list_anchors.return_value = {"count": 3, "views": self.db.list_anchor_views()}
        out = StringIO()
        with patch("falhv2.capabilities.CapabilityRegistry", return_value=reg), redirect_stdout(out):
            self.assertEqual(main(["list-anchors", "--station", "0", "--status", "fresh"]), 0)
        reg.list_anchors.assert_called_once_with(status_filter="fresh")
        result = json.loads(out.getvalue())
        self.assertEqual(result["count"], 2)
        self.assertEqual([v["yaw_deg"] for v in result["views"]], [0, 90])
