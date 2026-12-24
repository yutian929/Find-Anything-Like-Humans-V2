#!/usr/bin/env python3
"""ROS2 Bridge Node for RealMan L2:
- Synchronizes RGB + Depth + TF (map<-camera AND map<-base_footprint) + /odom speed -> ZMQ 'rgbd.pose'
- Subscribes to /rm_app/rm_slam_nav's /map (OccupancyGrid, TRANSIENT_LOCAL) -> ZMQ 'slam.grid' (with periodic heartbeat)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, deque
from dataclasses import dataclass, replace
import math
from pathlib import Path
import sys
import time

import cv2
import message_filters
import msgpack
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.srv import GetMap
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from tf2_ros import Buffer, TransformException, TransformListener
import zmq

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from falhv2.robot_adapter.models import GridData, camera_in_base
from falhv2.robot_adapter.ros2.rgbd_preprocess import RgbdPreprocessor
from falhv2.robot_adapter.ros2.static_grid import StaticGrid
from falhv2.robot_adapter.timing import closest_odom, validate_rgbd_timing


@dataclass(frozen=True)
class PendingFrame:
    color: CompressedImage
    depth: Image
    stamp: Time
    depth_stamp_ns: int
    queued_at: float


def packed_depth(msg: Image) -> np.ndarray:
    if msg.encoding != "16UC1":
        raise ValueError(f"expected 16UC1 depth, received {msg.encoding}")
    if min(msg.width, msg.height) <= 0 or msg.step < msg.width * 2 or len(msg.data) != msg.step * msg.height:
        raise ValueError("invalid depth dimensions or stride")
    pixels = np.ndarray(
        (msg.height, msg.width),
        dtype=">u2" if msg.is_bigendian else "<u2",
        buffer=msg.data,
        strides=(msg.step, 2),
    )
    return np.ascontiguousarray(pixels, dtype="<u2")


def transform_to_matrix(transform) -> np.ndarray:
    inner = transform.transform if hasattr(transform, "transform") else transform
    rot = inner.rotation
    trans = inner.translation
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat([rot.x, rot.y, rot.z, rot.w]).as_matrix()
    mat[:3, 3] = [trans.x, trans.y, trans.z]
    if not np.isfinite(mat).all():
        raise ValueError("TF transform contains non-finite values")
    return mat


def quat_to_yaw(q) -> float:
    return float(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("zyx")[0])


class L2RgbdSlamBridge(Node):
    def __init__(self, options, publisher: zmq.Socket | None):
        super().__init__("falhv2_l2_rgbd_slam_bridge")
        self.options = options
        self.preprocess = RgbdPreprocessor(options.rgbd_preprocess)
        self.publisher = publisher
        self.rgbd_topic = options.topic.encode("utf-8")
        self.grid_topic = options.grid_topic.encode("utf-8")
        self.pending: deque[PendingFrame] = deque(maxlen=8)
        self.stats = Counter()
        self.last_stamp_ns = 0
        self.color_info: CameraInfo | None = None
        self.depth_info: CameraInfo | None = None
        self.latest_grid_payload: bytes | None = None
        self.latest_grid_data: GridData | None = None
        self.grid_revision = 0
        self.static_grid = StaticGrid(options.map_manifest, self.get_logger()) if options.map_manifest else None
        self.odom_history_ns = int(options.odom_history_s * 1e9)
        self.odom_samples: deque[tuple[int, float, float]] = deque(
            maxlen=None if self.odom_history_ns else 50
        )

        namespace = options.camera_namespace.rstrip("/")
        self.create_subscription(
            CameraInfo, f"{namespace}/color/camera_info", self.on_color_info, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, f"{namespace}/depth/camera_info", self.on_depth_info, qos_profile_sensor_data
        )
        self.create_subscription(Odometry, options.odom_topic, self.on_odom, qos_profile_sensor_data)

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(OccupancyGrid, options.map_topic, self.on_map, map_qos)

        self.last_grid_received = 0.0
        if options.map_service and publisher is not None:
            self.map_client = self.create_client(GetMap, options.map_service)
            self.map_request = None
            self.create_timer(1.0, self.refresh_static_grid)

        self.tf_buffer = Buffer()
        # Only dynamic TF is lossy. Preserve latched /tf_static and map QoS.
        self.tf_listener = TransformListener(
            self.tf_buffer, self, spin_thread=False,
            qos=qos_profile_sensor_data if options.low_latency_rgbd else None,
        )
        self.decoder = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd")
                        if options.low_latency_rgbd and publisher is not None else None)
        self.inflight = None

        if publisher is not None:
            color_sub = message_filters.Subscriber(
                self, CompressedImage, f"{namespace}/color/image_raw/compressed", qos_profile=qos_profile_sensor_data
            )
            depth_sub = message_filters.Subscriber(
                self, Image, f"{namespace}/depth/image_raw", qos_profile=qos_profile_sensor_data
            )
            self.sync = message_filters.ApproximateTimeSynchronizer(
                [color_sub, depth_sub], queue_size=12, slop=options.sync_slop_ms / 1000.0
            )
            self.sync.registerCallback(self.enqueue_pair)
            if options.live_tf_pose:
                self.create_timer(0.1, self.publish_live_pose)
            self.create_timer(0.005, self.flush_pending)
            self.create_timer(2.0, self.republish_grid_heartbeat)
            self.create_timer(10.0, self.report)

    def on_color_info(self, msg: CameraInfo) -> None:
        self.color_info = msg

    def on_depth_info(self, msg: CameraInfo) -> None:
        self.depth_info = msg

    def on_odom(self, msg: Odometry) -> None:
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        wz = float(msg.twist.twist.angular.z)
        stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp_ns > 0 and all(math.isfinite(v) for v in (vx, vy, wz)):
            if self.odom_history_ns:
                # Retain by source time, independent of the odometry rate.
                cutoff = time.time_ns() - self.odom_history_ns
                if not cutoff <= stamp_ns <= time.time_ns() + int(self.options.max_future_ms * 1e6):
                    return
                if self.odom_samples and stamp_ns <= self.odom_samples[-1][0]:
                    return
                while self.odom_samples and self.odom_samples[0][0] < cutoff:
                    self.odom_samples.popleft()
            self.odom_samples.append((stamp_ns, math.hypot(vx, vy), abs(wz)))

    def publish_live_pose(self) -> None:
        # Latest common TF time is for live RPCs only. RGB-D always uses exposure time.
        target, base = self.options.target_frame, self.options.base_frame
        try:
            tf = self.tf_buffer.lookup_transform(target, base, Time())
            pose = {
                "type": "live_tf", "frame_id": target, "base_frame": base,
                "timestamp_ns": Time.from_msg(tf.header.stamp).nanoseconds,
                "T_map_base": transform_to_matrix(tf).tolist(),
            }
        except (TransformException, ValueError):
            return
        if self.color_info is not None and self.color_info.header.frame_id:
            frame = self.color_info.header.frame_id
            try:
                mount = self.tf_buffer.lookup_transform(base, frame, Time())
                pose.update(camera_frame=frame, T_base_camera=transform_to_matrix(mount).tolist(),
                            mount_timestamp_ns=Time.from_msg(mount.header.stamp).nanoseconds)
            except (TransformException, ValueError):
                pass  # Base pose is useful even when the moving mount is unavailable.
        self.publisher.send_multipart([b"tf.live", msgpack.packb(pose, use_bin_type=True)])

    def refresh_static_grid(self) -> None:
        # A transient-local static map may only be published once. Re-read
        # the source, never extend freshness from a cached heartbeat.
        now = time.monotonic()
        try:
            if self.map_request is not None:
                request, started = self.map_request
                if not request.done() and now - started < 5.0:
                    return
                self.map_request = None
                if not request.done():
                    request.cancel()
                elif self.last_grid_received < started:
                    self.on_map(request.result().map, refresh=True)
                return
            if now - self.last_grid_received >= 12.0 and self.map_client.service_is_ready():
                self.map_request = (self.map_client.call_async(GetMap.Request()), now)
        except Exception as exc:
            self.get_logger().warning(f"Static map refresh failed: {exc}")

    def on_map(self, msg: OccupancyGrid, *, refresh: bool = False) -> None:
        try:
            stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds or time.time_ns()
            yaw = quat_to_yaw(msg.info.origin.orientation)
            data = msg.data
            if self.static_grid is not None and msg.header.frame_id == self.options.target_frame:
                data = self.static_grid.restore(data, msg.info, yaw)
            grid = GridData.from_ros_occupancy_grid(
                data,
                width=msg.info.width,
                height=msg.info.height,
                resolution=msg.info.resolution,
                origin_x=msg.info.origin.position.x,
                origin_y=msg.info.origin.position.y,
                origin_yaw_rad=yaw,
                map_id=self.options.map_id or (msg.header.frame_id or "map"),
                revision=self.grid_revision + 1,
                timestamp_ns=stamp_ns,
            )
            if refresh and self.latest_grid_data is not None and grid.content_sha256 == self.latest_grid_data.content_sha256:
                grid = replace(grid, revision=self.grid_revision)
            self.grid_revision = grid.revision
            self.latest_grid_data = grid
            payload_dict = {
                "type": "slam_grid",
                "map_id": grid.map_id,
                "revision": grid.revision,
                "width": grid.width,
                "height": grid.height,
                "resolution": grid.resolution,
                "origin": list(grid.origin),
                "rows": list(grid.rows),
                "content_sha256": grid.content_sha256,
                "timestamp_ns": grid.timestamp_ns,
                "source_received_at_ns": time.time_ns(),
            }
            self.latest_grid_payload = msgpack.packb(payload_dict, use_bin_type=True)
            self.last_grid_received = time.monotonic()
            if self.publisher is not None:
                self.publisher.send_multipart([self.grid_topic, self.latest_grid_payload])
        except Exception as exc:
            self.get_logger().warning(f"Failed to convert OccupancyGrid: {exc}")

    def republish_grid_heartbeat(self) -> None:
        if self.publisher is not None and self.latest_grid_payload is not None:
            self.publisher.send_multipart([self.grid_topic, self.latest_grid_payload])

    def enqueue_pair(self, color: CompressedImage, depth: Image) -> None:
        self.stats["paired"] += 1
        color_stamp = Time.from_msg(color.header.stamp)
        depth_stamp_ns = Time.from_msg(depth.header.stamp).nanoseconds
        try:
            validate_rgbd_timing(
                color_stamp.nanoseconds, depth_stamp_ns, time.time_ns(),
                max_pair_skew_ns=int(self.options.sync_slop_ms * 1e6),
                max_age_ns=int(self.options.max_frame_age_ms * 1e6),
                max_future_ns=int(self.options.max_future_ms * 1e6),
            )
        except ValueError:
            if time.time_ns() - color_stamp.nanoseconds > int(self.options.max_frame_age_ms * 1e6):
                self.stats["late_arrival"] += 1
            self.stats["invalid"] += 1
            return
        if color_stamp.nanoseconds <= self.last_stamp_ns:
            self.stats["stale"] += 1
            return
        if len(self.pending) == self.pending.maxlen:
            self.stats["overflow"] += 1
        self.pending.append(PendingFrame(color, depth, color_stamp, depth_stamp_ns, time.monotonic()))

    def destroy_node(self):
        if self.decoder is not None:
            self.decoder.shutdown(wait=True, cancel_futures=True)
            self.inflight = None
        return super().destroy_node()

    def flush_pending(self) -> None:
        # Never queue work in the executor. While decoding, the bounded ROS
        # pending list continues to collect candidates for the next lookup.
        if self.inflight is not None:
            future, pair, tf_cam, tf_base, odom = self.inflight
            if future.done():
                self.inflight = None
                try:
                    self.publish_rgbd(pair, tf_cam, tf_base, odom, future.result())
                except (ValueError, cv2.error) as exc:
                    self.discard_invalid(exc)

        now = time.monotonic()
        timeout_s = self.options.tf_timeout_ms / 1000.0
        while self.pending and now - self.pending[0].queued_at > timeout_s:
            self.pending.popleft()
            self.stats["expired"] += 1
            self.stats["wait_timeout"] += 1
        if self.inflight is not None:
            return

        # Expired frames are removed while scanning for the newest usable pair.
        for pair in reversed(tuple(self.pending)):
            if time.time_ns() - pair.stamp.nanoseconds > int(self.options.max_frame_age_ms * 1e6):
                self.stats["expired"] += 1
                self.stats["aged_in_queue"] += 1
                self.pending.remove(pair)
                continue
            odom = closest_odom(
                self.odom_samples, pair.stamp.nanoseconds,
                max_skew_ns=int(self.options.odom_slop_ms * 1e6),
            )
            if odom is None:
                continue
            camera_frame = pair.color.header.frame_id
            if not camera_frame or pair.depth.header.frame_id != camera_frame:
                self.stats["invalid"] += 1
                self.pending.remove(pair)
                return
            try:
                tf_cam = self.tf_buffer.lookup_transform(self.options.target_frame, camera_frame, pair.stamp)
                tf_base = None
                for bf in (self.options.base_frame, "base_link", "base_footprint"):
                    try:
                        tf_base = self.tf_buffer.lookup_transform(self.options.target_frame, bf, pair.stamp)
                        break
                    except TransformException:
                        continue
                if tf_base is None:
                    continue
            except TransformException:
                continue
            try:
                if self.decoder is None:
                    images = self.decode(pair, self.color_info, self.depth_info)
                    self.publish_rgbd(pair, tf_cam, tf_base, odom, images)
                else:
                    future = self.decoder.submit(self.decode, pair, self.color_info, self.depth_info)
                    self.inflight = (future, pair, tf_cam, tf_base, odom)
            except (ValueError, cv2.error) as exc:
                self.discard_invalid(exc)
                self.pending.remove(pair)
                return
            self.last_stamp_ns = pair.stamp.nanoseconds
            newer = deque(
                (item for item in self.pending if item.stamp.nanoseconds > self.last_stamp_ns),
                maxlen=self.pending.maxlen,
            )
            self.stats["superseded"] += len(self.pending) - len(newer) - 1
            self.pending = newer
            return

    def discard_invalid(self, exc):
        self.stats["invalid"] += 1
        self.get_logger().warning(f"Discarded RGB-D pair: {exc}", throttle_duration_sec=5.0)

    def decode(self, pair: PendingFrame, color_info, depth_info):
        depth = packed_depth(pair.depth)
        compressed = np.frombuffer(pair.color.data, dtype=np.uint8)
        bgr = cv2.imdecode(compressed, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError("decoded color dimensions differ from aligned depth image")
        bgr, depth, intr = self.preprocess(
            bgr, depth, color_info, depth_info, pair.color.header.frame_id,
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb, depth, intr

    def publish_rgbd(self, pair: PendingFrame, tf_cam, tf_base,
                     odom: tuple[int, float, float], images) -> None:
        rgb, depth, intr = images
        stamp_ns = pair.stamp.nanoseconds
        T_map_cam = transform_to_matrix(tf_cam)
        T_map_base = transform_to_matrix(tf_base)
        T_base_cam = camera_in_base(T_map_base, T_map_cam)

        metadata = {
            "version": 2,
            "type": "rgbd_pose",
            "frame_id": stamp_ns,
            "timestamp_ns": stamp_ns,
            "timestamp_source": "ros_color_header",
            "width": intr["width"],
            "height": intr["height"],
            "depth_width": intr["width"],
            "depth_height": intr["height"],
            "color_intr": intr,
            "depth_intr": intr,
            "rgb_dtype": "uint8",
            "rgb_encoding": "rgb8",
            "depth_dtype": "uint16",
            "depth_encoding": "z16",
            "depth_scale_m": self.options.depth_scale_m,
            "pose_valid": True,
            "T_map_camera": T_map_cam.tolist(),
            "T_map_base": T_map_base.tolist(),
            "T_base_camera": T_base_cam.tolist(),
            "linear_speed_mps": float(odom[1]),
            "angular_speed_rps": float(odom[2]),
            "camera_frame": pair.color.header.frame_id,
            "base_frame": self.options.base_frame,
            "map_frame": self.options.target_frame,
            "map_id": self.latest_grid_data.map_id if self.latest_grid_data is not None else (self.options.map_id or self.options.target_frame),
            "sync": {"valid": True, "depth_timestamp_ns": pair.depth_stamp_ns,
                     "color_depth_skew_ns": abs(stamp_ns - pair.depth_stamp_ns),
                     "odom_timestamp_ns": odom[0], "odom_skew_ns": abs(stamp_ns - odom[0])},
            "camera_debug": {"publish_time_unix_ns": time.time_ns()},
        }
        assert self.publisher is not None
        parts = [self.rgbd_topic, msgpack.packb(metadata, use_bin_type=True), memoryview(rgb), memoryview(depth)]
        # Check after serialization, immediately before handing off to ZeroMQ.
        if self.decoder is not None and time.time_ns() - stamp_ns > int(self.options.max_frame_age_ms * 1e6):
            self.stats["expired"] += 1
            self.stats["aged_in_decode"] += 1
            return
        self.publisher.send_multipart(parts, copy=False)
        self.stats["published"] += 1

    def report(self) -> None:
        stats = " ".join(
            f"{k}={self.stats[k]}"
            for k in ("paired", "published", "expired", "overflow", "stale", "invalid", "superseded",
                      "late_arrival", "wait_timeout", "aged_in_queue", "aged_in_decode")
        )
        grid_ok = "yes" if self.latest_grid_payload is not None else "no"
        self.get_logger().info(f"{stats} pending={len(self.pending)} grid_ready={grid_ok}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="ipc://@l2_rgbd_live")
    parser.add_argument("--topic", default="rgbd.pose")
    parser.add_argument("--grid-topic", default="slam.grid")
    parser.add_argument("--camera-namespace", default="/head_cam")
    parser.add_argument("--map-topic", default="/map")
    parser.add_argument("--map-service", default="")
    parser.add_argument("--map-manifest", default="")
    parser.add_argument("--odom-topic", default="/odom")
    parser.add_argument("--target-frame", default="map")
    parser.add_argument("--base-frame", default="base_footprint")
    parser.add_argument("--map-id", default=None)
    parser.add_argument("--sync-slop-ms", type=float, default=15.0)
    parser.add_argument("--odom-slop-ms", type=float, default=100.0)
    parser.add_argument("--max-frame-age-ms", type=float, default=500.0)
    parser.add_argument("--max-future-ms", type=float, default=100.0)
    parser.add_argument("--tf-timeout-ms", type=float, default=150.0)
    parser.add_argument("--depth-scale-m", type=float, default=0.001)
    parser.add_argument("--odom-history-s", type=float, default=0.0)
    parser.add_argument("--live-tf-pose", action="store_true")
    parser.add_argument("--low-latency-rgbd", action="store_true")
    parser.add_argument("--rgbd-preprocess", type=json.loads, default={})
    return parser.parse_args()


def main() -> int:
    options = parse_args()
    cv2.setNumThreads(1)
    if not options.endpoint.startswith("ipc://"):
        raise SystemExit("--endpoint must use ipc:// for local subscribers")

    with zmq.Context() as context, context.socket(zmq.PUB) as publisher:
        publisher.setsockopt(zmq.SNDHWM, 4)
        publisher.setsockopt(zmq.LINGER, 0)
        publisher.bind(options.endpoint)
        rclpy.init(args=[])
        node = None
        try:
            node = L2RgbdSlamBridge(options, publisher)
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        except Exception:
            if rclpy.ok():
                raise
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
