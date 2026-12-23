from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Box:
    center: np.ndarray
    size: np.ndarray
    yaw: float
    partial: bool = False

    @cached_property
    def diagonal(self):
        return float(np.linalg.norm(self.size))


@dataclass(frozen=True)
class Observation:
    local_id: int
    label: str
    confidence: float
    box: Box
    xyz: np.ndarray
    colors: np.ndarray
    pixels: np.ndarray
    mask_bbox: tuple[int, int, int, int]
    feature: np.ndarray | None = None
    mask_cells: np.ndarray | None = None
    detail_feature: np.ndarray | None = None


@dataclass(frozen=True)
class Frame:
    index: int
    frame_id: int
    stamp_ns: int
    K: np.ndarray
    T_map_camera: np.ndarray
    rgb: np.ndarray | None
    raw_depth: np.ndarray
    person_mask: np.ndarray | None
    observations: list[Observation]
    depth_hint: np.ndarray | None = None
    context_transform: np.ndarray | None = None
