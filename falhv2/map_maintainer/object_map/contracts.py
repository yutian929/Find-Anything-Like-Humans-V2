"""Boundary between the L2 robot stream, an object-map algorithm, and object.db.

An algorithm receives map-frame RGB-D frames and optional occupancy grids. It
publishes complete snapshots through ObjectMapStore.publish_instances or
MapWriter.submit_instances. Object IDs must remain stable within a snapshot;
cross-session matching against object.db belongs to the new algorithm.
"""
from __future__ import annotations

from typing import Literal, NotRequired, Protocol, Sequence, TypedDict

from falhv2.robot_adapter.models import GridData, RGBDFrame


class MapObject(TypedDict):
    id: int
    state: Literal["present", "uncertain", "absent"]
    corners: Sequence[Sequence[float]]  # Eight map-frame XYZ corners, metres.
    geometry_version: NotRequired[int]


class ObjectMapUpdate(TypedDict):
    frame_id: int
    timestamp_ns: int
    globals: Sequence[MapObject]
    deleted_global_ids: NotRequired[Sequence[int]]


class ObjectMapAlgorithm(Protocol):
    def process_frame(
        self,
        frame: RGBDFrame,
        grid: GridData | None,
        previous_objects: Sequence[MapObject],
    ) -> ObjectMapUpdate:
        """Return the complete current object map for this processed frame."""
