"""Decode the L2 ZeroMQ sensor stream into robot-neutral data contracts."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import msgpack
import numpy as np
import zmq

from falhv2.robot_adapter.models import CameraIntrinsics, GridData, RGBDFrame, as_rigid_transform


def latest_rgbd_pose(l2: dict, *, timeout_s: float = 2.0) -> RGBDFrame:
    """Wait for one fresh synchronized exposure on a private L2 subscription."""
    frame, _ = _latest_rgbd_message(l2, timeout_s=timeout_s)
    return frame


def capture_rgbd_pose(l2: dict, *, timeout_s: float = 5.0) -> tuple[RGBDFrame, dict, np.ndarray]:
    """Keep the selected exposure's L2 metadata and original Z16 samples for export."""
    frame, parts = _latest_rgbd_message(l2, timeout_s=timeout_s, not_before_ns=time.time_ns())
    meta = msgpack.unpackb(parts[1], raw=False)
    depth_z16 = np.frombuffer(parts[3], dtype="<u2").reshape(frame.depth_m.shape)
    return frame, meta, depth_z16


def _latest_rgbd_message(l2: dict, *, timeout_s: float, not_before_ns: int = 0) -> tuple[RGBDFrame, list[bytes]]:
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 30:
        raise ValueError("frame_timeout_s must be in (0, 30]")
    deadline = time.monotonic() + timeout_s
    max_age = l2["max_frame_age_ms"] * 1e6
    max_future = l2["max_future_ms"] * 1e6
    with zmq.Context.instance().socket(zmq.SUB) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVHWM, 2)
        socket.setsockopt(zmq.SUBSCRIBE, b"rgbd.pose")
        socket.connect(l2["stream_endpoint"])
        while (remaining := deadline - time.monotonic()) > 0:
            if not socket.poll(math.ceil(remaining * 1000)):
                break
            latest = None
            # Drain queued multipart messages without chasing a continuous producer.
            for _ in range(4):
                try:
                    parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                    frame = decode_rgbd_pose(parts)
                except zmq.Again:
                    break
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
                if (frame.timestamp_ns >= not_before_ns
                        and -max_future <= time.time_ns() - frame.timestamp_ns <= max_age
                        and (latest is None or frame.timestamp_ns > latest.timestamp_ns)):
                    latest = frame
                    latest_parts = parts
            if latest is not None and time.time_ns() - latest.timestamp_ns <= max_age:
                return latest, latest_parts
    raise TimeoutError("No fresh L2 rgbd.pose frame with synchronized depth and pose")


def receive_stream_parts(socket: zmq.Socket) -> tuple[memoryview, ...]:
    """Retain ZMQ buffers until decoded or superseded, without copying discarded images."""
    return tuple(part.buffer for part in socket.recv_multipart(copy=False))


@dataclass(frozen=True)
class RGBDPacket:
    """Validated metadata and borrowed image buffers, ready for deferred decoding."""

    frame_id: int
    timestamp_ns: int
    intrinsics: CameraIntrinsics
    T_map_camera: np.ndarray
    T_map_base: np.ndarray
    map_id: str
    camera_frame: str
    linear_speed_mps: float
    angular_speed_rps: float
    depth_scale_m: float
    rgb_buffer: bytes | memoryview
    depth_buffer: bytes | memoryview

    def decode(self) -> RGBDFrame:
        h, w = self.intrinsics.height, self.intrinsics.width
        rgb = np.frombuffer(self.rgb_buffer, dtype=np.uint8).reshape(h, w, 3).copy()
        depth_m = np.frombuffer(self.depth_buffer, dtype="<u2").reshape(h, w).astype(np.float32) * self.depth_scale_m
        return RGBDFrame(
            frame_id=self.frame_id, timestamp_ns=self.timestamp_ns, rgb=rgb, depth_m=depth_m,
            intrinsics=self.intrinsics, T_map_camera=self.T_map_camera, T_map_base=self.T_map_base,
            map_id=self.map_id, camera_frame=self.camera_frame, clock_domain="unix",
            linear_speed_mps=self.linear_speed_mps, angular_speed_rps=self.angular_speed_rps,
        )


def decode_rgbd_pose(parts: Sequence[bytes | memoryview]) -> RGBDFrame:
    return parse_rgbd_packet(parts).decode()


def parse_rgbd_packet(parts: Sequence[bytes | memoryview]) -> RGBDPacket:
    if len(parts) != 4 or parts[0] != b"rgbd.pose":
        raise ValueError("Expected rgbd.pose metadata, RGB, and depth payloads")
    meta = msgpack.unpackb(parts[1], raw=False)
    if not isinstance(meta, dict) or meta.get("version") != 2 or meta.get("type") != "rgbd_pose":
        raise ValueError("Unsupported L2 RGB-D stream protocol")
    if meta.get("pose_valid") is not True or meta.get("rgb_encoding", "rgb8") != "rgb8":
        raise ValueError("L2 RGB-D frame has no valid pose or RGB encoding")
    if meta.get("depth_encoding", "z16") != "z16":
        raise ValueError("L2 depth encoding must be z16")
    if isinstance(meta.get("sync"), dict) and meta["sync"].get("valid") is not True:
        raise ValueError("L2 frame synchronization is invalid")
    w, h = meta.get("width"), meta.get("height")
    if type(w) is not int or type(h) is not int or w <= 0 or h <= 0 or w * h > 20_000_000:
        raise ValueError("Invalid L2 image dimensions")
    if len(parts[2]) != w * h * 3 or len(parts[3]) != w * h * 2:
        raise ValueError("L2 image payload size does not match metadata")
    intr = meta["color_intr"]
    if not isinstance(intr, dict):
        raise ValueError("L2 color_intr must be a mapping")
    scale = float(meta["depth_scale_m"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("L2 depth_scale_m must be positive and finite")
    timestamp_ns = int(meta["timestamp_ns"])
    if timestamp_ns <= 0:
        raise ValueError("L2 frame timestamp is missing")
    return RGBDPacket(
        frame_id=int(meta["frame_id"]), timestamp_ns=timestamp_ns,
        rgb_buffer=parts[2], depth_buffer=parts[3], depth_scale_m=scale,
        intrinsics=CameraIntrinsics(w, h, float(intr["fx"]), float(intr["fy"]),
                                    float(intr["ppx"]), float(intr["ppy"])),
        T_map_camera=as_rigid_transform(meta["T_map_camera"], "T_map_camera"),
        T_map_base=as_rigid_transform(meta["T_map_base"], "T_map_base"),
        map_id=str(meta.get("map_id") or ""),
        camera_frame=str(meta.get("camera_frame") or "head_cam_color_optical_frame"),
        linear_speed_mps=float(meta.get("linear_speed_mps", 0.0)),
        angular_speed_rps=float(meta.get("angular_speed_rps", 0.0)),
    )


def decode_slam_grid(parts: Sequence[bytes | memoryview]) -> GridData:
    if len(parts) != 2 or parts[0] != b"slam.grid":
        raise ValueError("Expected slam.grid metadata payload")
    meta = msgpack.unpackb(parts[1], raw=False)
    if not isinstance(meta, dict) or meta.get("type") != "slam_grid":
        raise ValueError("Unsupported L2 grid stream protocol")
    width, height = int(meta["width"]), int(meta["height"])
    rows = tuple(str(row) for row in meta["rows"])
    if width <= 0 or height <= 0 or len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError("L2 grid dimensions do not match rows")
    if any(set(row) - {".", "#", "?"} for row in rows):
        raise ValueError("L2 grid contains unsupported cell values")
    return GridData(
        map_id=str(meta["map_id"]), revision=int(meta["revision"]),
        width=width, height=height, resolution=float(meta["resolution"]),
        origin=(float(meta["origin"][0]), float(meta["origin"][1])),
        rows=rows, content_sha256=str(meta["content_sha256"]),
        timestamp_ns=int(meta["timestamp_ns"]),
    )
