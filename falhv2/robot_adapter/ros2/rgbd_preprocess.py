"""Rectify registered RGB-D onto one pinhole grid without modifying the ROS streams."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    enabled: bool = False
    output_width: int = 640
    output_height: int = 480
    resize_mode: str = "center_crop"
    undistort_color: bool = True
    undistort_depth: bool = False

    def __post_init__(self):
        if not all(type(v) is bool for v in (self.enabled, self.undistort_color, self.undistort_depth)):
            raise ValueError("RGB-D enable and undistort options must be booleans")
        if self.resize_mode != "center_crop":
            raise ValueError("RGB-D resize_mode must be center_crop")
        if any(type(v) is not int or not 0 < v < 32767 for v in (self.output_width, self.output_height)):
            raise ValueError("invalid RGB-D output dimensions")


def _distortion(info, correct):
    d = np.asarray(info.d, dtype=np.float64)
    if np.allclose(d, 0, atol=1e-6):
        return None
    if not correct:
        raise ValueError("expected undistorted images")
    if (info.distortion_model not in ("plumb_bob", "rational_polynomial")
            or d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all()):
        raise ValueError("unsupported RGB-D distortion model or coefficients")
    return d


class RgbdPreprocessor:
    def __init__(self, config):
        self.cfg = PreprocessConfig(**config)
        self._key = None

    def _configure(self, width, height, color, depth):
        cfg = self.cfg
        k = np.asarray(color.k, dtype=np.float64).reshape(3, 3)
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("invalid camera intrinsics")
        if not np.allclose(color.k, depth.k, rtol=1e-5, atol=1e-5):
            raise ValueError("aligned color and depth intrinsics differ")
        dc = _distortion(color, cfg.enabled and cfg.undistort_color)
        dd = _distortion(depth, cfg.enabled and cfg.undistort_depth)
        if cfg.enabled:
            w, h = cfg.output_width, cfg.output_height
            scale = max(w / width, h / height)
            # Match pixel centers, including the half-pixel shift when resampling.
            tx = (w - 1 - scale * (width - 1)) / 2
            ty = (h - 1 - scale * (height - 1)) / 2
            target = np.array([[scale, 0, tx], [0, scale, ty], [0, 0, 1]]) @ k
            self._color_maps = cv2.initUndistortRectifyMap(k, dc, None, target, (w, h), cv2.CV_32FC1)
            self._depth_maps = cv2.initUndistortRectifyMap(
                np.asarray(depth.k, dtype=np.float64).reshape(3, 3), dd, None, target, (w, h), cv2.CV_32FC1,
            )
            k, width, height = target, w, h
        self._intr = dict(width=width, height=height, fx=float(k[0, 0]), fy=float(k[1, 1]),
                          ppx=float(k[0, 2]), ppy=float(k[1, 2]))

    def __call__(self, bgr, depth, color_info, depth_info, frame_id):
        height, width = depth.shape
        if bgr.shape[:2] != depth.shape:
            raise ValueError("decoded color dimensions differ from aligned depth image")
        infos = (color_info, depth_info)
        for info in infos:
            if info is None:
                raise ValueError("waiting for color and depth CameraInfo")
            if info.header.frame_id != frame_id or (info.width, info.height) != (width, height):
                raise ValueError("CameraInfo frame or dimensions differ from the aligned image")
        key = (width, height, frame_id, tuple((tuple(i.k), tuple(i.d), i.distortion_model) for i in infos))
        if key != self._key:
            self._configure(width, height, *infos)
            self._key = key
        if self.cfg.enabled:
            bgr = cv2.remap(bgr, *self._color_maps, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, *self._depth_maps, cv2.INTER_NEAREST)
        return bgr, depth, self._intr.copy()
