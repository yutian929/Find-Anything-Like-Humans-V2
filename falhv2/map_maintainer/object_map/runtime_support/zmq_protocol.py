"""Decode the local RGB-D ZMQ protocol and construct Cubify inputs."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import msgpack
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from falhv2.map_maintainer.object_map.cubifyanything.boxes import DepthInstance3DBoxes
from falhv2.map_maintainer.object_map.cubifyanything.measurement import DepthMeasurementInfo, ImageMeasurementInfo
from falhv2.map_maintainer.object_map.cubifyanything.orientation import ImageOrientation, ROT_Z
from falhv2.map_maintainer.object_map.cubifyanything.sensor import PosedSensorInfo, SensorArrayInfo


@dataclass(frozen=True)
class RGBDPoseFrame:
    frame_id: int
    timestamp_ns: int
    rgb: np.ndarray
    depth_m: np.ndarray
    T_map_camera: np.ndarray
    K: np.ndarray
    meta: dict[str, Any]


@dataclass(frozen=True)
class DynamicMaskFrame:
    frame_id: int
    mask: np.ndarray
    meta: dict[str, Any]


def _as_transform(value: Any, name: str) -> np.ndarray:
    transform = np.asarray(value, dtype=np.float32)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(transform[3], (0, 0, 0, 1), atol=1e-5):
        raise ValueError(f"{name} has an invalid homogeneous last row")
    return transform


def decode_rgbd(parts: Sequence[bytes], expected_topic: str) -> RGBDPoseFrame:
    if len(parts) != 4:
        raise ValueError(f"Expected four RGB-D message parts, received {len(parts)}")
    topic, packed_meta, rgb_bytes, depth_bytes = parts
    if topic.decode("utf-8") != expected_topic:
        raise ValueError(f"Unexpected RGB-D topic: {topic!r}")
    meta = msgpack.unpackb(packed_meta, raw=False)
    if meta.get("type") != "rgbd_pose":
        raise ValueError(f"Unsupported message type: {meta.get('type')!r}")
    if not meta.get("pose_valid", False) or meta.get("T_map_camera") is None:
        raise ValueError("Frame has no valid synchronized camera pose")

    height, width = int(meta["height"]), int(meta["width"])
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image size: {width}x{height}")
    rgb_dtype = np.dtype(meta["rgb_dtype"])
    depth_dtype = np.dtype(meta["depth_dtype"])
    if rgb_dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB, got {rgb_dtype}")
    rgb = np.frombuffer(rgb_bytes, dtype=rgb_dtype)
    depth_raw = np.frombuffer(depth_bytes, dtype=depth_dtype)
    if rgb.size != height * width * 3 or depth_raw.size != height * width:
        raise ValueError("RGB-D payload size does not match metadata")

    scale = float(meta["depth_scale_m"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid depth scale: {scale}")
    # frombuffer() inherits the read-only ZMQ payload; own the array before
    # handing it to PyTorch/TensorRT.
    rgb = np.ascontiguousarray(rgb.reshape(height, width, 3)).copy()
    depth_m = np.ascontiguousarray(
        depth_raw.reshape(height, width).astype(np.float32) * scale
    )
    intr = meta["color_intr"]
    K = np.asarray([
        [float(intr["fx"]), 0.0, float(intr["ppx"])],
        [0.0, float(intr["fy"]), float(intr["ppy"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    return RGBDPoseFrame(
        frame_id=int(meta["frame_id"]),
        timestamp_ns=int(meta["timestamp_ns"]),
        rgb=rgb,
        depth_m=depth_m,
        T_map_camera=_as_transform(meta["T_map_camera"], "T_map_camera"),
        K=K,
        meta=meta,
    )


def decode_dynamic_mask(
    parts: Sequence[bytes], expected_topic: str
) -> DynamicMaskFrame:
    if len(parts) != 3:
        raise ValueError(f"Expected three mask message parts, received {len(parts)}")
    topic, packed_meta, mask_bytes = parts
    if topic.decode("utf-8") != expected_topic:
        raise ValueError(f"Unexpected mask topic: {topic!r}")
    meta = msgpack.unpackb(packed_meta, raw=False)
    if meta.get("type") != "nvblox_dynamic_mask":
        raise ValueError(f"Unsupported mask type: {meta.get('type')!r}")
    height, width = int(meta["height"]), int(meta["width"])
    mask = np.frombuffer(mask_bytes, dtype=np.uint8)
    if height <= 0 or width <= 0 or mask.size != height * width:
        raise ValueError("Dynamic-mask payload size does not match metadata")
    return DynamicMaskFrame(
        frame_id=int(meta["frame_id"]),
        mask=mask.reshape(height, width).copy(),
        meta=meta,
    )


def _camera_to_gravity(pose: torch.Tensor) -> torch.Tensor:
    z_rotation = torch.eye(4, dtype=pose.dtype, device=pose.device)
    z_rotation[:3, :3] = ROT_Z[
        (ImageOrientation.UPRIGHT, ImageOrientation.UPRIGHT)
    ].to(pose)
    adjusted_pose = pose @ torch.linalg.inv(z_rotation)
    fake_corners = DepthInstance3DBoxes(
        np.asarray([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]], dtype=np.float32)
    ).corners[:, [1, 5, 4, 0, 2, 6, 7, 3]]
    fake_corners = torch.cat(
        (fake_corners, torch.ones_like(fake_corners[..., :1])), dim=-1
    ).to(pose)
    fake_corners = (
        torch.linalg.inv(adjusted_pose) @ fake_corners.permute(0, 2, 1)
    ).permute(0, 2, 1)[..., :3]
    basis = torch.stack([
        (fake_corners[:, 1] - fake_corners[:, 0])
        / torch.linalg.norm(fake_corners[:, 1] - fake_corners[:, 0], dim=-1)[:, None],
        (fake_corners[:, 3] - fake_corners[:, 0])
        / torch.linalg.norm(fake_corners[:, 3] - fake_corners[:, 0], dim=-1)[:, None],
        (fake_corners[:, 4] - fake_corners[:, 0])
        / torch.linalg.norm(fake_corners[:, 4] - fake_corners[:, 0], dim=-1)[:, None],
    ], dim=1).permute(0, 2, 1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        euler = Rotation.from_matrix(basis[-1].cpu().numpy()).as_euler("yxz")
    gravity = Rotation.from_euler("xz", euler[1:]).as_matrix()
    return torch.as_tensor(gravity, dtype=pose.dtype, device=pose.device)


def frame_to_cubify_sample(frame: RGBDPoseFrame, depth_m: np.ndarray) -> dict:
    if depth_m.shape != frame.depth_m.shape:
        raise ValueError(f"Refined depth shape mismatch: {depth_m.shape}")
    height, width = depth_m.shape
    K = torch.from_numpy(frame.K.copy())[None]
    image_info = ImageMeasurementInfo(size=(width, height), K=K.clone())
    depth_info = DepthMeasurementInfo(size=(width, height), K=K.clone())
    pose = torch.from_numpy(frame.T_map_camera.copy()).float()

    wide = PosedSensorInfo()
    wide.image = image_info
    wide.depth = depth_info
    wide.RT = torch.eye(4, dtype=torch.float32)[None]
    wide.T_gravity = _camera_to_gravity(pose)[None]

    ground_truth = PosedSensorInfo()
    ground_truth.RT = pose[None]
    ground_truth.depth = depth_info

    sensors = SensorArrayInfo()
    sensors.wide = wide
    sensors.gt = ground_truth
    return {
        "wide": {
            "image": torch.from_numpy(np.moveaxis(frame.rgb, -1, 0).copy())[None],
            "depth": torch.from_numpy(np.ascontiguousarray(depth_m))[None],
        },
        "sensor_info": sensors,
        "meta": {
            "video_id": "rgbd_pose_zmq",
            "timestamp": frame.timestamp_ns / 1e9,
            "timestamp_ns": frame.timestamp_ns,
            "frame_id": frame.frame_id,
            "publisher_meta": frame.meta,
        },
    }
