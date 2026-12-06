"""Shared data models and compatibility exports for the L3 storage API."""
from .models import (
    OPTICAL_TO_FLU,
    CameraIntrinsics,
    CameraMount,
    GridData,
    RGBDFrame,
    as_rigid_transform,
    base_xy_yaw_from_transform,
    build_planner_camera_config,
    pose_2d_to_matrix,
)

_STORAGE_EXPORTS = {"SCHEMA_VERSION", "VALID_INSTANCE_STATES", "VALID_VIEW_STATUSES",
                    "WorldDatabase", "WorldFastWriter"}


def __getattr__(name):
    if name in _STORAGE_EXPORTS:
        from importlib import import_module
        return getattr(import_module("falhv2.contracts.world_db"), name)
    raise AttributeError(name)

__all__ = [
    "OPTICAL_TO_FLU",
    "CameraIntrinsics",
    "CameraMount",
    "GridData",
    "RGBDFrame",
    "SCHEMA_VERSION",
    "VALID_INSTANCE_STATES",
    "VALID_VIEW_STATUSES",
    "WorldDatabase",
    "WorldFastWriter",
    "as_rigid_transform",
    "base_xy_yaw_from_transform",
    "build_planner_camera_config",
    "pose_2d_to_matrix",
]
