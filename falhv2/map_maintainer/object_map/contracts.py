"""Boundary between the L2 robot stream, an object-map algorithm, and object.db.

An algorithm receives map-frame RGB-D frames and optional occupancy grids. It
publishes complete snapshots through ObjectMapStore.publish_instances or
MapWriter.submit_instances. Object IDs must remain stable within a snapshot;
cross-session matching against object.db belongs to the new algorithm.
"""
from __future__ import annotations

from typing import Literal, Protocol, Sequence, TypedDict

from falhv2.robot_adapter.models import GridData, RGBDFrame


class _RequiredMapObject(TypedDict):
    id: int
    state: Literal["present", "uncertain", "absent"]
    corners: Sequence[Sequence[float]]  # Eight map-frame XYZ corners, metres.


class MapObject(_RequiredMapObject, total=False):
    geometry_version: int


class _RequiredObjectMapUpdate(TypedDict):
    frame_id: int
    timestamp_ns: int
    globals: Sequence[MapObject]


class ObjectMapUpdate(_RequiredObjectMapUpdate, total=False):
    deleted_global_ids: Sequence[int]


class ObjectMapAlgorithm(Protocol):
    def process_frame(
        self,
        frame: RGBDFrame,
        grid: GridData | None,
        previous_objects: Sequence[MapObject],
    ) -> ObjectMapUpdate:
        """Return the complete current object map for this processed frame."""


def validate_update(frame: RGBDFrame, update: ObjectMapUpdate) -> None:
    """Reject partial or mismatched plugin output before replacing object.db."""
    if not isinstance(update, dict) or not all(k in update for k in ("frame_id", "timestamp_ns", "globals")):
        raise ValueError("ObjectMapAlgorithm must return a complete ObjectMapUpdate")
    if int(update["frame_id"]) != frame.frame_id or int(update["timestamp_ns"]) != frame.timestamp_ns:
        raise ValueError("ObjectMapAlgorithm returned an update for a different L2 frame")
    objects = update["globals"]
    if not isinstance(objects, (list, tuple)):
        raise ValueError("ObjectMapUpdate.globals must be a complete list")
    ids = [int(obj["id"]) for obj in objects]
    if len(ids) != len(set(ids)):
        raise ValueError("ObjectMapUpdate contains duplicate global IDs")
