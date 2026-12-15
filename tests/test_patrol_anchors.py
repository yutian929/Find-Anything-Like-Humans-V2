"""Patrol tests with temporary databases, an in-memory robot and a real snapshot writer."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from falhv2.cli import main
from falhv2.capabilities.patrol import patrol_anchors
from falhv2.capabilities.registry import CapabilityRegistry
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.paths import SOURCE_ROOT
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.models import CameraIntrinsics, GridData, RGBDFrame, pose_2d_to_matrix


class PatrolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        shutil.copytree(SOURCE_ROOT / "configs", root / "configs")
        with patch.dict(os.environ, FALHV2_HOME=tmp.name, FALHV2_SESSION=""):
            self.reg = CapabilityRegistry(root / "configs/falhv2.yaml")
        self.assertTrue(self.reg.snapshot_db_path.is_relative_to(root))
        self.reg.cfg["navigate"]["wait_snapshot_timeout_s"] = 0.03
        # A full-height wall separates station 9 from 1 and 5.
        grid = GridData.from_ros_occupancy_grid(
            [100 if i % 50 == 33 else 0 for i in range(50*25)],
            50, 25, 0.2, 0., 0., map_id="mock")
        self.start = {"x": 1.1, "y": 2.5, "yaw_rad": 0.25}
        self.robot = self.reg.robot_client = MockRobotAdapter({"grid": asdict(grid), "pose": self.start})
        self.writer = SnapshotMaintainer({}, self.reg.snapshots)
        self.nav = self.robot.navigate_to_pose
        self.robot.navigate_to_pose = Mock(side_effect=self.drive)
        self.plan = {"grid_sha256": grid.content_sha256, "anchors": [
            {"station_index": s, "region_id": 1, "position": [x, 2.5],
             "observations": [{"yaw_index": y, "yaw_rad": math.radians(30*y), "object_ids": []}
                              for y in ys]} for s, x, ys in [(1, 5.1, [0]), (5, 2.1, [0, 3])]]}

    def publish(self):
        self.reg.snapshots.publish_anchor_plan(self.plan, grid_revision_used=1,
                                               object_revision_used=1, map_id="mock")

    def drive(self, x, y, yaw, **kwargs):
        result = self.nav(x, y, yaw, **kwargs)
        tf = pose_2d_to_matrix(x, y, yaw)
        self.writer.on_frame(RGBDFrame(
            frame_id=1, timestamp_ns=time.time_ns(), map_id="mock",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8), depth_m=np.ones((4, 4), dtype=np.float32),
            intrinsics=CameraIntrinsics(4, 4, 4., 4., 2., 2.), T_map_base=tf, T_map_camera=tf))
        return result

    def cli(self, *args):
        buf = io.StringIO()
        with patch("falhv2.capabilities.CapabilityRegistry", return_value=self.reg), redirect_stdout(buf):
            rc = main(["patrol-anchors", *args])
        return rc, json.loads(buf.getvalue())

    def test_empty_then_new_plan_then_preview(self):
        self.assertNotEqual(self.cli("--all")[0], 0)
        self.publish()
        rc, out = self.cli("--all", "--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertEqual([s["station_index"] for s in out["route"]], [5, 1])
        self.assertEqual(out["reachable_views"], 3)
        self.assertAlmostEqual(out["estimated_distance_m"], 4.)
        self.robot.navigate_to_pose.assert_not_called()
        self.assertEqual(self.reg.list_anchors(status_filter="unvisited")["count"], 3)

    def test_all_refreshes_then_pending_and_return_home(self):
        self.publish()
        rc, out = self.cli("--all", "--return-home")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["refreshed"], 3)
        self.assertEqual(self.robot.navigate_to_pose.call_count, 4)
        self.assertEqual(self.robot.get_pose(), self.start)
        self.assertEqual(self.reg.list_anchors(status_filter="fresh")["count"], 3)
        self.assertEqual(self.cli("--pending")[1]["status"], "nothing_pending")
        self.assertEqual(self.robot.navigate_to_pose.call_count, 4)
        self.assertEqual(self.cli("--all")[1]["refreshed"], 3)
        self.reg.snapshots.mark_all_stale("test")
        self.assertEqual(self.cli("--resume")[1]["refreshed"], 3)

    def test_disconnected_keeps_reachable_and_reports_partial(self):
        self.plan["anchors"].append({"station_index": 9, "region_id": 2, "position": [8.1, 2.5],
                                     "observations": [{"yaw_index": 0, "yaw_rad": 0., "object_ids": []}]})
        self.publish()
        rc, out = self.cli("--all")
        self.assertEqual(rc, 1)
        self.assertEqual(out["status"], "partial")
        self.assertEqual(out["unreachable"], [{"station_index": 9, "yaw_indices": [0]}])
        self.assertEqual(self.robot.navigate_to_pose.call_count, 3)
        self.assertEqual(self.cli("--pending")[1]["status"], "unreachable")
        self.assertEqual(self.robot.navigate_to_pose.call_count, 3)

    def test_stop_on_no_snapshot_then_resume(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = self.nav
        out = patrol_anchors(self.reg, return_home=True)
        self.assertEqual(out["status"], "snapshot_not_refreshed", out)
        self.assertEqual(self.robot.navigate_to_pose.call_count, 1)
        self.robot.navigate_to_pose.side_effect = self.drive
        self.assertEqual(self.cli("--pending")[1]["refreshed"], 3)

    def test_stop_on_navigation_failure_and_only_retry_missing(self):
        self.publish()
        def reject_second(*args, **kwargs):
            if self.robot.navigate_to_pose.call_count == 2:
                return {"status": "rejected"}
            return self.drive(*args, **kwargs)
        self.robot.navigate_to_pose.side_effect = reject_second
        rc, out = self.cli("--all", "--return-home")
        self.assertEqual((rc, out["status"], out["refreshed"]), (1, "navigation_failed", 1))
        self.assertEqual(self.robot.navigate_to_pose.call_count, 2)
        self.assertEqual(self.cli("--pending")[1]["refreshed"], 2)

    def test_plan_change_aborts(self):
        self.publish()
        def change(*args, **kwargs):
            res = self.drive(*args, **kwargs)
            self.publish()
            return res
        self.robot.navigate_to_pose.side_effect = change
        rc, out = self.cli("--all")
        self.assertEqual(rc, 1)
        self.assertIn("changed", out["error"])
        self.robot.navigate_to_pose.assert_called_once()

    def test_wrong_grid_and_replay_cannot_move(self):
        self.publish()
        self.robot.config["grid"]["content_sha256"] = "changed"
        self.assertIn("grid changed", self.cli("--all")[1]["error"])
        self.reg.replaying = True
        self.assertNotEqual(self.cli("--all")[0], 0)
        self.robot.navigate_to_pose.assert_not_called()

    def test_same_station_yaws_wrap_at_zero_and_use_incoming_heading(self):
        self.plan["anchors"] = [{"station_index": 0, "region_id": 1, "position": [1.1, 2.5],
                                 "observations": [{"yaw_index": y, "yaw_rad": math.radians(y * 30),
                                                   "object_ids": []} for y in [1, 5, 11]]}]
        self.robot.config["pose"] = dict(self.start, yaw_rad=math.radians(-29))
        self.publish()
        out = self.cli("--all", "--dry-run")[1]
        self.assertEqual(out["route"][0]["yaw_indices"], [11, 1, 5])
        self.assertEqual(out["estimated_distance_m"], 0.0)
        self.robot.navigate_to_pose.assert_not_called()

    def test_cli_scope_must_be_explicit(self):
        from contextlib import redirect_stderr
        self.publish()
        for flags in ([], ["--all", "--pending"], ["--al"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.cli(*flags)
            self.assertEqual(error.exception.code, 2)
        self.robot.navigate_to_pose.assert_not_called()

    def test_timeouts_and_bad_poses_block_movement(self):
        self.publish()
        for invalid in ["0", "nan", "-3"]:
            self.assertNotEqual(self.cli("--all", "--timeout-s", invalid)[0], 0)
        self.robot.config["pose"] = dict(self.start, yaw_rad=math.nan)
        self.assertNotEqual(self.cli("--all")[0], 0)
        self.robot.navigate_to_pose.assert_not_called()
