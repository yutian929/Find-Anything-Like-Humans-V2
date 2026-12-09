"""Interface for the category-free 3D object-map algorithm.

The algorithm consumes L2 frames and the current L2 grid. It publishes one
complete set of map-frame boxes. No class labels or cached L2 calibration live
in the object map.
"""
from __future__ import annotations

from typing import Protocol, Sequence, TypedDict

from falhv2.robot_adapter.models import GridData, RGBDFrame


class ObjectBox(TypedDict):
    id: int
    corners_map: Sequence[Sequence[float]]  # Eight XYZ corners in metres.


class ObjectMapUpdate(TypedDict):
    frame_id: int
    timestamp_ns: int
    boxes: Sequence[ObjectBox]


class ObjectMapAlgorithm(Protocol):
    def process_frame(
        self,
        frame: RGBDFrame,
        grid: GridData | None,
        previous_boxes: Sequence[ObjectBox],
    ) -> ObjectMapUpdate | None:
        """Return the complete current set of boxes, or None to skip publication."""
