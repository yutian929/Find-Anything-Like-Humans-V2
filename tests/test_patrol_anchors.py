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


class PatrolFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        shutil.copytree(SOURCE_ROOT / "configs", root / "configs")
        environment = patch.dict(os.environ, FALHV2_HOME=str(root), FALHV2_SESSION="")
        environment.start()
        self.addCleanup(environment.stop)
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


class PatrolTests(PatrolFixture):
    def test_empty_then_new_plan_then_preview(self):
        self.assertNotEqual(self.cli("--all")[0], 0)
        self.publish()
        rc, out = self.cli("--all", "--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertEqual([s["station_index"] for s in out["route"]], [5, 1])
        self.assertEqual(out["planned_views"], 3)
        self.assertEqual(out["reachability_check"], "on_navigation")
        self.assertEqual(out["distance_metric"], "euclidean")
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

    def test_tight_start_is_not_snapped_or_rejected_and_return_uses_actual_pose(self):
        # x=6.3 is only 30 cm from the wall, inside the old inflation radius.
        pose = self.robot.config["pose"] = dict(self.start, x=6.3)
        self.publish()
        with patch.object(self.robot, "get_robot_spec", side_effect=AssertionError("local clearance check")):
            rc, preview = self.cli("--all", "--return-home", "--dry-run")
            self.assertEqual(rc, 0, preview)
            self.assertEqual(preview["start_pose"], pose)
            self.assertEqual(preview["planned_views"], 3)
            self.assertAlmostEqual(preview["estimated_distance_m"], 8.4)
            self.robot.navigate_to_pose.assert_not_called()
            rc, out = self.cli("--all", "--return-home")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out["refreshed"], 3)
        self.assertEqual(self.robot.navigate_to_pose.call_count, 4)
        self.assertEqual(self.robot.get_pose(), pose)

    def test_first_goal_rejected_by_navigation_stops_patrol_and_return(self):
        self.robot.config["pose"] = dict(self.start, x=6.3)
        self.publish()
        self.robot.navigate_to_pose.side_effect = None
        self.robot.navigate_to_pose.return_value = {"status": "rejected", "error": "No valid path"}
        rc, out = self.cli("--pending", "--return-home")
        self.assertEqual((rc, out["status"], out["refreshed"]), (1, "navigation_failed", 0))
        self.assertEqual(out["failed_view"]["nav_status"], "rejected")
        self.assertEqual(out["failed_view"]["details"]["error"], "No valid path")
        self.robot.navigate_to_pose.assert_called_once()
        self.assertNotIn("return_status", out)

    def test_local_wall_does_not_filter_goals_accepted_by_navigation(self):
        self.plan["anchors"].append({"station_index": 9, "region_id": 2, "position": [8.1, 2.5],
                                     "observations": [{"yaw_index": 0, "yaw_rad": 0., "object_ids": []}]})
        self.publish()
        rc, preview = self.cli("--all", "--dry-run")
        self.assertEqual(rc, 0, preview)
        self.assertEqual([s["station_index"] for s in preview["route"]], [5, 1, 9])
        self.robot.navigate_to_pose.assert_not_called()
        rc, out = self.cli("--all")
        self.assertEqual((rc, out["status"], out["refreshed"]), (0, "completed", 4))
        self.assertEqual(out["unreachable"], [])
        self.assertEqual(self.robot.navigate_to_pose.call_count, 4)
        self.assertEqual(self.cli("--pending")[1]["status"], "nothing_pending")

    def test_invalid_anchor_geometry_never_reaches_navigation(self):
        self.publish()
        for invalid in ({"position": [math.inf, 1.]}, {"yaw_rad": math.nan}):
            views = self.reg.list_anchors()
            views["views"][-1].update(invalid)
            with patch.object(self.reg, "list_anchors", return_value=views):
                rc, out = self.cli("--all")
            self.assertEqual((rc, out["status"]), (1, "error"))
        self.robot.navigate_to_pose.assert_not_called()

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

    def test_retry_same_heading_once_then_continue_without_double_counting(self):
        self.publish()

        def abort_second(*args, **kwargs):
            if self.robot.navigate_to_pose.call_count == 2:
                return {"status": "aborted", "yaw_error_deg": 57.44}
            return self.drive(*args, **kwargs)

        self.robot.navigate_to_pose.side_effect = abort_second
        with patch("falhv2.capabilities.patrol.time.sleep") as pause:
            rc, out = self.cli("--all", "--timeout-s", "42")
        self.assertEqual((rc, out["status"], out["refreshed"]), (0, "completed", 3))
        pause.assert_called_once_with(1.0)
        calls = self.robot.navigate_to_pose.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[1], calls[2])
        self.assertEqual(calls[2].kwargs["timeout_s"], 42)
        self.assertEqual(len(out["visits"]), 3)
        visit = out["visits"][1]
        self.assertEqual([a["status"] for a in visit["attempts"]], ["aborted", "succeeded"])
        self.assertEqual(visit["attempts"][0]["yaw_error_deg"], 57.44)
        self.assertEqual(visit["nav_status"], "succeeded")
        self.assertTrue(visit["snapshot_refreshed"])

    def test_repeated_abort_stops_without_another_goal_or_return(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = [
            {"status": "aborted"}, {"status": "aborted", "error": "Could not plan"}]
        with patch("falhv2.capabilities.patrol.time.sleep") as pause:
            rc, out = self.cli("--pending", "--return-home")
        pause.assert_called_once_with(1.0)
        self.assertEqual((rc, out["status"], out["refreshed"]), (1, "navigation_failed", 0))
        self.assertEqual(self.robot.navigate_to_pose.call_count, 2)
        self.assertEqual(len(out["visits"]), 1)
        self.assertEqual(len(out["failed_view"]["attempts"]), 2)
        self.assertEqual(out["failed_view"]["details"]["error"], "Could not plan")
        self.assertNotIn("return_status", out)

    def test_no_retry_on_opt_out_or_unconfirmed_outcome(self):
        self.publish()
        for status in ("aborted", "timeout", "canceled", "rejected", "unknown"):
            with self.subTest(status=status), patch("falhv2.capabilities.patrol.time.sleep") as pause:
                self.robot.navigate_to_pose.reset_mock()
                self.robot.navigate_to_pose.side_effect = [{"status": status}]
                flags = ["--no-retry"] if status == "aborted" else []
                rc, out = self.cli("--all", *flags)
                self.assertEqual((rc, out["status"]), (1, "navigation_failed"))
                self.robot.navigate_to_pose.assert_called_once()
                pause.assert_not_called()

    def test_retry_checks_map_after_waiting(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = [{"status": "aborted"}]

        def change_map(_seconds):
            self.robot.config["grid"]["content_sha256"] = "changed"

        with patch("falhv2.capabilities.patrol.time.sleep", side_effect=change_map):
            rc, out = self.cli("--all")
        self.assertEqual(rc, 1)
        self.assertIn("grid changed", out["error"])
        self.robot.navigate_to_pose.assert_called_once()

    def test_interruption_during_retry_delay_prevents_resend(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = [{"status": "aborted"}]
        with patch("falhv2.capabilities.patrol.time.sleep", side_effect=KeyboardInterrupt):
            rc, out = self.cli("--all", "--return-home")
        self.assertEqual((rc, out["status"]), (1, "interrupted"))
        self.robot.navigate_to_pose.assert_called_once()

    def test_rpc_timeout_does_not_resend_a_possibly_active_goal(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = TimeoutError("No reply")
        with patch("falhv2.capabilities.patrol.time.sleep") as pause:
            rc, out = self.cli("--all")
        self.assertEqual((rc, out["status"], out["error"]), (1, "error", "No reply"))
        self.robot.navigate_to_pose.assert_called_once()
        pause.assert_not_called()

    def test_return_home_retries_original_pose_without_repeating_views(self):
        self.publish()

        def abort_first_return(*args, **kwargs):
            if self.robot.navigate_to_pose.call_count == 4:
                return {"status": "aborted"}
            return self.drive(*args, **kwargs)

        self.robot.navigate_to_pose.side_effect = abort_first_return
        with patch("falhv2.capabilities.patrol.time.sleep") as pause:
            rc, out = self.cli("--all", "--return-home")
        pause.assert_called_once_with(1.0)
        self.assertEqual((rc, out["status"], out["refreshed"]), (0, "completed", 3))
        self.assertEqual([a["status"] for a in out["return_attempts"]], ["aborted", "succeeded"])
        self.assertEqual(out["return_status"], "succeeded")
        calls = self.robot.navigate_to_pose.call_args_list
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[-1], calls[-2])
        self.assertEqual(self.robot.get_pose(), self.start)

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
