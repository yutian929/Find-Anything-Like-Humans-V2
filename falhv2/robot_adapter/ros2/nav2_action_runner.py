#!/usr/bin/env python3
"""ROS2 Nav2 client script for /rm_app/rm_slam_nav:
- Query live robot base pose (map <- base_footprint) and /odom velocity
- Execute or dry-run Nav2 /navigate_to_pose action with timeout and steady-state settle wait
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, TransformException, TransformListener


NAV_TREE = Path(__file__).resolve().with_name("realman_navigate_to_pose.xml")


class Nav2RunnerNode(Node):
    def __init__(self, action_name: str, odom_topic: str):
        super().__init__("falhv2_nav2_runner")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.action_client = ActionClient(self, NavigateToPose, action_name)
        self.linear_speed = 0.0
        self.angular_speed = 0.0
        self.odom_received = False
        self.create_subscription(Odometry, odom_topic, self._on_odom, qos_profile_sensor_data)

    def _on_odom(self, msg: Odometry) -> None:
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        wz = float(msg.twist.twist.angular.z)
        if all(math.isfinite(v) for v in (vx, vy, wz)):
            self.linear_speed = math.hypot(vx, vy)
            self.angular_speed = abs(wz)
            self.odom_received = True

    def lookup_base_pose(self, map_frame: str, base_frame: str, timeout_s: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout_s
        last_err = None
        candidate_frames = [base_frame] + (["base_link"] if base_frame != "base_link" else ["base_footprint"])
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            for bframe in candidate_frames:
                try:
                    tf = self.tf_buffer.lookup_transform(map_frame, bframe, Time())
                    t = tf.transform.translation
                    r = tf.transform.rotation
                    mat = np.eye(4, dtype=np.float64)
                    mat[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
                    mat[:3, 3] = [t.x, t.y, t.z]
                    yaw = float(math.atan2(mat[1, 0], mat[0, 0]))
                    return {
                        "x": float(t.x),
                        "y": float(t.y),
                        "z": float(t.z),
                        "yaw_rad": yaw,
                        "yaw_deg": round(math.degrees(yaw), 2),
                        "base_frame": bframe,
                        "linear_speed_mps": round(self.linear_speed, 4),
                        "angular_speed_rps": round(self.angular_speed, 4),
                        "T_map_base": mat.tolist(),
                    }
                except TransformException as exc:
                    last_err = exc
        raise TimeoutError(f"Could not lookup TF {map_frame}<-{base_frame}: {last_err}")

    def navigate(
        self,
        x: float,
        y: float,
        yaw_rad: float,
        *,
        map_frame: str = "map",
        base_frame: str = "base_footprint",
        timeout_s: float = 90.0,
        settle_s: float = 1.5,
        dry_run: bool = False,
    ) -> dict:
        if not NAV_TREE.is_file():
            raise FileNotFoundError(f"Missing RealMan Nav2 behavior tree: {NAV_TREE}")
        start_pose = self.lookup_base_pose(map_frame, base_frame, timeout_s=3.0)
        server_ready = self.action_client.wait_for_server(timeout_sec=3.0)
        goal_info = {"x": float(x), "y": float(y), "yaw_rad": float(yaw_rad), "yaw_deg": round(math.degrees(yaw_rad), 2)}
        if dry_run:
            return {
                "status": "dry_run_ready" if server_ready else "action_server_unavailable",
                "action_server_ready": bool(server_ready),
                "behavior_tree": str(NAV_TREE),
                "goal": goal_info,
                "start_pose": start_pose,
            }
        if not server_ready:
            raise RuntimeError("Nav2 action server /navigate_to_pose is not available")

        goal_msg = NavigateToPose.Goal()
        # RealMan loads two goal checkers. The stock tree leaves FollowPath's
        # goal_checker_id empty, which aborts before the controller can move.
        goal_msg.behavior_tree = str(NAV_TREE)
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = map_frame
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        goal_msg.pose.pose.position.z = 0.0
        qx, qy, qz, qw = Rotation.from_euler("z", float(yaw_rad)).as_quat()
        goal_msg.pose.pose.orientation.x = float(qx)
        goal_msg.pose.pose.orientation.y = float(qy)
        goal_msg.pose.pose.orientation.z = float(qz)
        goal_msg.pose.pose.orientation.w = float(qw)

        started = time.monotonic()
        send_future = self.action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=5.0)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return {
                "status": "rejected",
                "goal": goal_info,
                "start_pose": start_pose,
                "elapsed_s": round(time.monotonic() - started, 2),
            }

        result_future = goal_handle.get_result_async()
        deadline = started + float(timeout_s)
        while not result_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)

        if not result_future.done():
            cancel_future = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=2.0)
            end_pose = self.lookup_base_pose(map_frame, base_frame, timeout_s=1.5)
            return {
                "status": "timeout",
                "goal": goal_info,
                "final_pose": end_pose,
                "elapsed_s": round(time.monotonic() - started, 2),
            }

        res = result_future.result()
        code_map = {
            GoalStatus.STATUS_SUCCEEDED: "succeeded",
            GoalStatus.STATUS_CANCELED: "canceled",
            GoalStatus.STATUS_ABORTED: "aborted",
        }
        status_str = code_map.get(res.status, f"status_{res.status}")

        # Wait briefly for chassis motion to settle before snapshot capture
        if status_str == "succeeded" and settle_s > 0:
            settle_deadline = time.monotonic() + settle_s
            while time.monotonic() < settle_deadline:
                rclpy.spin_once(self, timeout_sec=0.05)
                if self.odom_received and self.linear_speed <= 0.03 and self.angular_speed <= 0.05:
                    break

        final_pose = self.lookup_base_pose(map_frame, base_frame, timeout_s=2.0)
        xy_err = math.hypot(final_pose["x"] - x, final_pose["y"] - y)
        yaw_err_deg = math.degrees(abs(math.remainder(final_pose["yaw_rad"] - yaw_rad, 2.0 * math.pi)))
        return {
            "status": status_str,
            "goal": goal_info,
            "final_pose": final_pose,
            "xy_error_m": round(xy_err, 4),
            "yaw_error_deg": round(yaw_err_deg, 2),
            "elapsed_s": round(time.monotonic() - started, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pose = sub.add_parser("pose")
    p_pose.add_argument("--map-frame", default="map")
    p_pose.add_argument("--base-frame", default="base_footprint")
    p_pose.add_argument("--odom-topic", default="/odom")
    p_pose.add_argument("--action-name", default="/navigate_to_pose")

    p_nav = sub.add_parser("navigate")
    p_nav.add_argument("--x", type=float, required=True)
    p_nav.add_argument("--y", type=float, required=True)
    p_nav.add_argument("--yaw-rad", type=float, required=True)
    p_nav.add_argument("--timeout-s", type=float, default=90.0)
    p_nav.add_argument("--settle-s", type=float, default=1.5)
    p_nav.add_argument("--dry-run", action="store_true")
    p_nav.add_argument("--map-frame", default="map")
    p_nav.add_argument("--base-frame", default="base_footprint")
    p_nav.add_argument("--odom-topic", default="/odom")
    p_nav.add_argument("--action-name", default="/navigate_to_pose")

    args = parser.parse_args()
    rclpy.init(args=[])
    node = Nav2RunnerNode(args.action_name, args.odom_topic)
    try:
        if args.cmd == "pose":
            out = node.lookup_base_pose(args.map_frame, args.base_frame)
        else:
            out = node.navigate(
                args.x,
                args.y,
                args.yaw_rad,
                map_frame=args.map_frame,
                base_frame=args.base_frame,
                timeout_s=args.timeout_s,
                settle_s=args.settle_s,
                dry_run=args.dry_run,
            )
        print(json.dumps(out, ensure_ascii=False))
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
