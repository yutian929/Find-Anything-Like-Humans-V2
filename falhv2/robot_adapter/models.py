"""Robot-neutral frame, grid, pose and calibration data contracts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Sequence

import numpy as np


OPTICAL_TO_FLU = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def as_rigid_transform(matrix: Any, name: str = "transform") -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(arr[3], (0.0, 0.0, 0.0, 1.0), atol=1e-4):
        raise ValueError(f"{name} must have homogeneous bottom row [0, 0, 0, 1]")
    rot = arr[:3, :3]
    if not np.allclose(rot @ rot.T, np.eye(3), atol=2e-3) or abs(np.linalg.det(rot) - 1.0) > 2e-3:
        raise ValueError(f"{name} rotation block must be proper orthogonal (SO(3))")
    out = np.eye(4, dtype=np.float64)
    u, _, vt = np.linalg.svd(rot)
    r_clean = u @ vt
    if np.linalg.det(r_clean) < 0:
        u[:, -1] *= -1.0
        r_clean = u @ vt
    out[:3, :3] = r_clean
    out[:3, 3] = arr[:3, 3]
    return out


def camera_in_base(T_map_base: np.ndarray, T_map_camera: np.ndarray) -> np.ndarray:
    """Express two rigid TF poses in the base frame without a general matrix solve."""
    base_from_map = T_map_base[:3, :3].T
    relative = np.eye(4, dtype=np.float64)
    relative[:3, :3] = base_from_map @ T_map_camera[:3, :3]
    relative[:3, 3] = base_from_map @ (T_map_camera[:3, 3] - T_map_base[:3, 3])
    return relative


def base_xy_yaw_from_transform(T_map_base: np.ndarray) -> tuple[float, float, float]:
    T = as_rigid_transform(T_map_base, "T_map_base")
    x, y = float(T[0, 3]), float(T[1, 3])
    yaw = float(math.atan2(T[1, 0], T[0, 0]))
    return x, y, yaw


def pose_2d_to_matrix(x: float, y: float, yaw_rad: float, z: float = 0.0) -> np.ndarray:
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return np.array(
        [
            [c, -s, 0.0, float(x)],
            [s,  c, 0.0, float(y)],
            [0.0, 0.0, 1.0, float(z)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if int(self.width) <= 0 or int(self.height) <= 0:
            raise ValueError("Camera dimensions must be positive integers")
        vals = (self.fx, self.fy, self.cx, self.cy)
        if not all(math.isfinite(float(v)) for v in vals) or min(self.fx, self.fy) <= 0:
            raise ValueError("Camera intrinsics must be finite with positive focal lengths")

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
        }

    def K_matrix(self, dtype=np.float32) -> np.ndarray:
        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=dtype,
        )


@dataclass(frozen=True)
class CameraMount:
    """Camera optical mount in robot base frame (FLU: x-forward, y-left, z-up).

    Matches PointCamera convention: base_from_optical = Rz(yaw) @ Ry(pitch) @ Rx(roll) @ OPTICAL_TO_FLU,
    where positive pitch looks downward.
    """
    position_in_base_m: tuple[float, float, float]
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    @classmethod
    def from_T_base_camera(cls, T_base_camera: np.ndarray) -> "CameraMount":
        T = as_rigid_transform(T_base_camera, "T_base_camera")
        r_flu = T[:3, :3] @ OPTICAL_TO_FLU.T
        sin_pitch = float(np.clip(-r_flu[2, 0], -1.0, 1.0))
        pitch = math.asin(sin_pitch)
        if abs(sin_pitch) < 0.999999:
            roll = math.atan2(float(r_flu[2, 1]), float(r_flu[2, 2]))
            yaw = math.atan2(float(r_flu[1, 0]), float(r_flu[0, 0]))
        else:
            roll = 0.0
            yaw = math.atan2(float(-r_flu[0, 1]), float(r_flu[1, 1]))
        pos = tuple(float(v) for v in T[:3, 3])
        return cls(
            position_in_base_m=pos,
            roll_deg=math.degrees(roll),
            pitch_deg=math.degrees(pitch),
            yaw_deg=math.degrees(yaw),
        )

    def to_T_base_camera(self) -> np.ndarray:
        r, p, y = (math.radians(v) for v in (self.roll_deg, self.pitch_deg, self.yaw_deg))
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rz @ ry @ rx @ OPTICAL_TO_FLU
        T[:3, 3] = np.asarray(self.position_in_base_m, dtype=np.float64)
        return T

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_in_base_m": [float(v) for v in self.position_in_base_m],
            "roll_deg": float(self.roll_deg),
            "pitch_deg": float(self.pitch_deg),
            "yaw_deg": float(self.yaw_deg),
        }


def build_planner_camera_config(
    intrinsics: CameraIntrinsics,
    mount: CameraMount,
    min_distance_m: float | None = None,
    max_distance_m: float | None = None,
    extra_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return calibration only by default. L4 owns the observation thresholds."""
    quality = {}
    if min_distance_m is not None:
        quality["min_distance_m"] = float(min_distance_m)
    if max_distance_m is not None:
        quality["max_distance_m"] = float(max_distance_m)
    if extra_quality:
        quality.update(extra_quality)
    return {
        "camera": {
            **intrinsics.to_dict(),
            "distortion_model": "plumb_bob",
            "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "mount": mount.to_dict(),
        "observation_quality": quality,
    }


@dataclass(frozen=True)
class RGBDFrame:
    frame_id: int
    timestamp_ns: int
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: CameraIntrinsics
    T_map_camera: np.ndarray
    T_map_base: np.ndarray | None = None
    map_id: str | None = None
    camera_frame: str = "head_cam_color_optical_frame"
    clock_domain: str = "unix"
    linear_speed_mps: float = 0.0
    angular_speed_rps: float = 0.0


@dataclass(frozen=True)
class GridData:
    """2D occupancy grid in SLAM map frame.

    rows[0] is the TOP row (+Y), rows[-1] is the BOTTOM row (origin_y).
    Characters: '.' free, '#' occupied, '?' unknown.
    """
    map_id: str
    revision: int
    width: int
    height: int
    resolution: float
    origin: tuple[float, float]
    rows: tuple[str, ...]
    content_sha256: str
    timestamp_ns: int

    @staticmethod
    def content_digest(rows: Sequence[str], resolution: float, origin: Sequence[float]) -> str:
        payload = "\n".join(rows) + f"|{resolution:.6f}|{origin[0]:.6f}|{origin[1]:.6f}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def geometry(self) -> dict[str, Any]:
        return {"width": self.width, "height": self.height, "resolution": self.resolution,
                "origin": list(self.origin)}

    @classmethod
    def from_ros_occupancy_grid(
        cls,
        data: Sequence[int] | np.ndarray,
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        origin_yaw_rad: float = 0.0,
        *,
        map_id: str = "slam_map",
        revision: int = 1,
        timestamp_ns: int = 0,
        occupied_thresh: int = 50,
    ) -> "GridData":
        w, h = int(width), int(height)
        res = float(resolution)
        if w <= 0 or h <= 0 or not math.isfinite(res) or res <= 0:
            raise ValueError(f"Invalid OccupancyGrid geometry: {w}x{h} @ {res}")
        arr = np.asarray(data, dtype=np.int16).reshape(h, w)
        if abs(math.remainder(float(origin_yaw_rad), 2.0 * math.pi)) > 1e-3:
            c, s = math.cos(origin_yaw_rad), math.sin(origin_yaw_rad)
            corners_local = np.array([[0.0, 0.0], [w * res, 0.0], [0.0, h * res], [w * res, h * res]])
            rot = np.array([[c, -s], [s, c]])
            corners_world = corners_local @ rot.T + np.array([origin_x, origin_y])
            min_xy = corners_world.min(axis=0)
            max_xy = corners_world.max(axis=0)
            new_w = max(1, int(math.ceil((max_xy[0] - min_xy[0]) / res)))
            new_h = max(1, int(math.ceil((max_xy[1] - min_xy[1]) / res)))
            xs = min_xy[0] + (np.arange(new_w) + 0.5) * res - origin_x
            ys = min_xy[1] + (np.arange(new_h) + 0.5) * res - origin_y
            gx, gy = np.meshgrid(xs, ys)
            lx = (c * gx + s * gy) / res
            ly = (-s * gx + c * gy) / res
            ix = np.floor(lx).astype(np.int32)
            iy = np.floor(ly).astype(np.int32)
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            resampled = np.full((new_h, new_w), -1, dtype=np.int16)
            resampled[valid] = arr[iy[valid], ix[valid]]
            arr = resampled
            w, h = new_w, new_h
            origin_x, origin_y = float(min_xy[0]), float(min_xy[1])

        chars = np.full((h, w), ord("?"), dtype=np.uint8)
        chars[(arr >= 0) & (arr < occupied_thresh)] = ord(".")
        chars[arr >= occupied_thresh] = ord("#")
        chars_top_down = chars[::-1]
        rows = tuple(row.tobytes().decode("ascii") for row in chars_top_down)
        digest = cls.content_digest(rows, res, (origin_x, origin_y))
        return cls(
            map_id=str(map_id or "slam_map"),
            revision=int(revision),
            width=w,
            height=h,
            resolution=res,
            origin=(float(origin_x), float(origin_y)),
            rows=rows,
            content_sha256=digest,
            timestamp_ns=int(timestamp_ns),
        )

    def to_scene_grid(self) -> dict[str, Any]:
        return {
            "rows": list(self.rows),
            "resolution": float(self.resolution),
            "origin": [float(self.origin[0]), float(self.origin[1])],
        }
