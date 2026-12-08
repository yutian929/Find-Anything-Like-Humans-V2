"""Decode the L2 ZeroMQ sensor stream into robot-neutral data contracts."""
from __future__ import annotations

import math
from typing import Sequence

import msgpack
import numpy as np

from falhv2.robot_adapter.models import CameraIntrinsics, GridData, RGBDFrame, as_rigid_transform


def decode_rgbd_pose(parts: Sequence[bytes]) -> RGBDFrame:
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
    rgb = np.frombuffer(parts[2], dtype=np.uint8).reshape(h, w, 3).copy()
    depth_m = np.frombuffer(parts[3], dtype="<u2").reshape(h, w).astype(np.float32) * scale
    return RGBDFrame(
        frame_id=int(meta["frame_id"]), timestamp_ns=timestamp_ns,
        rgb=rgb, depth_m=depth_m,
        intrinsics=CameraIntrinsics(w, h, float(intr["fx"]), float(intr["fy"]),
                                    float(intr["ppx"]), float(intr["ppy"])),
        T_map_camera=as_rigid_transform(meta["T_map_camera"], "T_map_camera"),
        T_map_base=as_rigid_transform(meta["T_map_base"], "T_map_base"),
        map_id=str(meta.get("map_id") or ""),
        camera_frame=str(meta.get("camera_frame") or "head_cam_color_optical_frame"),
        clock_domain="unix",
        linear_speed_mps=float(meta.get("linear_speed_mps", 0.0)),
        angular_speed_rps=float(meta.get("angular_speed_rps", 0.0)),
    )


def decode_slam_grid(parts: Sequence[bytes]) -> GridData:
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
