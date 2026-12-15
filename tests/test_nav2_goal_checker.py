"""Check the RealMan Nav2 request without starting ROS or driving a base."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree

from scipy.spatial.transform import Rotation

from falhv2.robot_adapter.ros2.navigator import NAV_RUNNER_SCRIPT


class Nav2GoalCheckerTests(unittest.TestCase):
    def setUp(self):
        # The standalone runner is normally loaded by the robot's ROS Python.
        modules = {name: MagicMock() for name in (
            "action_msgs.msg", "geometry_msgs.msg", "nav2_msgs.action", "nav_msgs.msg",
            "rclpy", "rclpy.action", "rclpy.node", "rclpy.qos", "rclpy.time", "tf2_ros",
        )}
        modules["rclpy.node"].Node = object
        with patch.dict(sys.modules, modules):
            self.runner = runpy.run_path(str(NAV_RUNNER_SCRIPT))["Nav2RunnerNode"]
        self.node = MagicMock()
        self.client = self.node.action_client
        self.client.wait_for_server.return_value = True

    def test_request_selects_general_checker_for_follow_path(self):
        self.client.send_goal_async.return_value.result.return_value.accepted = False
        self.runner.navigate(self.node, 1.44, .25, -1.05)
        self.client.send_goal_async.assert_called_once()
        goal = self.client.send_goal_async.call_args.args[0]
        self.assertEqual(goal.pose.header.frame_id, "map")
        pose = goal.pose.pose
        self.assertEqual((pose.position.x, pose.position.y), (1.44, .25))
        q = pose.orientation
        self.assertAlmostEqual(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_rotvec()[2], -1.05)
        tree = Path(goal.behavior_tree)
        self.assertTrue(tree.is_absolute())
        actions = ElementTree.parse(tree).findall(".//FollowPath")
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].get("goal_checker_id"), "general_goal_checker")
        self.assertEqual(actions[0].get("controller_id"), "FollowPath")

    def test_dry_run_reports_tree_without_dispatch(self):
        result = self.runner.navigate(self.node, 1.44, .25, -1.05, dry_run=True)
        self.assertEqual(result["status"], "dry_run_ready")
        self.assertTrue(Path(result["behavior_tree"]).is_file())
        self.client.send_goal_async.assert_not_called()
