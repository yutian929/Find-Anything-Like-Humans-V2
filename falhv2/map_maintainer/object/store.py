"""Object map store facade and portable (pickle-free) tracker checkpointing."""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

from falhv2.map_maintainer.storage.world_store import WorldDatabase

CHECKPOINT_VERSION = 2


class ObjectMapStore:
    """Focused facade for L3 Object Map (`object.db`) persistence."""

    def __init__(self, object_db_path: str | Path, snapshot_db_path: str | Path | None = None,
                 object_refs_dir: str | Path | None = None):
        self._db = WorldDatabase(
            object_db_path,
            snapshot_db_path=snapshot_db_path,
            object_refs_dir=object_refs_dir,
        )

    @property
    def db_path(self) -> Path:
        return self._db.path

    @property
    def coordinator(self) -> WorldDatabase:
        return self._db

    def ensure_initialized(self, *, session_id: str | None = None, map_id: str | None = None) -> None:
        self._db.ensure_initialized(session_id=session_id, map_id=map_id)

    def upsert_grid(self, grid: Any) -> int:
        return self._db.upsert_grid(grid)

    def update_camera_calibration(self, camera_config: dict[str, Any]) -> None:
        self._db.update_camera_calibration(camera_config)

    def publish_instances(self, tracking_snapshot: dict[str, Any], **kwargs: Any) -> int:
        return self._db.publish_instances(tracking_snapshot, **kwargs)

    def read_present_centers(self) -> dict[int, tuple[float, float, float]]:
        return self._db.read_present_centers()

    def load_tracking_checkpoint(self, **kwargs: Any) -> bytes | None:
        return self._db.load_tracking_checkpoint(**kwargs)

    def reset_objects(self) -> dict[str, Any]:
        return self._db.reset_objects()

    def get_summary(self) -> dict[str, Any]:
        return self._db.get_world_summary()


def _pack_array(arr: np.ndarray | None) -> dict[str, Any] | None:
    if arr is None:
        return None
    contiguous = np.ascontiguousarray(arr)
    return {
        "__nd__": True,
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "data": contiguous.tobytes(),
    }


def _unpack_array(obj: Any) -> np.ndarray | None:
    if obj is None:
        return None
    return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(tuple(obj["shape"])).copy()


def _pack_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if isinstance(val, np.ndarray):
        return _pack_array(val)
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple)):
        return [_pack_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _pack_value(v) for k, v in val.items()}
    if hasattr(val, "center") and hasattr(val, "axes") and hasattr(val, "extent"):
        return _pack_obb(val)
    if hasattr(val, "points_world") and hasattr(val, "camera_world"):
        return _pack_ref(val)
    return str(val)


def _unpack_value(val: Any) -> Any:
    if isinstance(val, dict):
        if val.get("__nd__"):
            return _unpack_array(val)
        return {k: _unpack_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_unpack_value(v) for v in val]
    return val


def _pack_obb(obb: Any) -> dict[str, Any] | None:
    if obb is None:
        return None
    return {
        "center": _pack_array(np.asarray(obb.center, dtype=np.float32)),
        "axes": _pack_array(np.asarray(obb.axes, dtype=np.float32)),
        "extent": _pack_array(np.asarray(obb.extent, dtype=np.float32)),
    }


def _unpack_obb(data: dict[str, Any] | None) -> Any:
    if data is None:
        return None
    from falhv2.map_maintainer.object.tracking.instance_manager import OBB
    return OBB(
        center=_unpack_array(data["center"]),
        axes=_unpack_array(data["axes"]),
        extent=_unpack_array(data["extent"]),
    )


def _pack_ref(ref: Any) -> dict[str, Any] | None:
    if ref is None:
        return None
    return {
        "feature": _pack_array(ref.feature),
        "points_world": _pack_array(ref.points_world),
        "camera_world": _pack_array(ref.camera_world),
        "quality": float(ref.quality),
        "qualified": bool(ref.qualified),
        "point_rgb": _pack_array(ref.point_rgb),
        "source_frame_id": None if ref.source_frame_id is None else int(ref.source_frame_id),
        "source_timestamp_ns": None if ref.source_timestamp_ns is None else int(ref.source_timestamp_ns),
        "bbox_world": _pack_obb(ref.bbox_world),
        "truncated": None if ref.truncated is None else bool(ref.truncated),
        "metrics": _pack_value(ref.metrics),
    }


def _unpack_ref(data: dict[str, Any] | None) -> Any:
    if data is None:
        return None
    from falhv2.map_maintainer.object.tracking.instance_manager import ReferenceView
    return ReferenceView(
        feature=_unpack_array(data["feature"]),
        points_world=_unpack_array(data["points_world"]),
        camera_world=_unpack_array(data["camera_world"]),
        quality=float(data["quality"]),
        qualified=bool(data.get("qualified", False)),
        point_rgb=_unpack_array(data.get("point_rgb")),
        source_frame_id=data.get("source_frame_id"),
        source_timestamp_ns=data.get("source_timestamp_ns"),
        bbox_world=_unpack_obb(data.get("bbox_world")),
        truncated=data.get("truncated"),
        metrics=_unpack_value(data.get("metrics") or {}),
    )


def _pack_global(inst: Any) -> dict[str, Any]:
    return {
        "global_id": int(inst.global_id),
        "candidate_id": int(inst.candidate_id),
        "registered_ns": int(inst.registered_ns),
        "bbox": _pack_obb(inst.bbox),
        "references": [_pack_ref(r) for r in inst.references],
        "position_state": str(inst.position_state),
        "visibility": str(inst.visibility),
        "last_check_ns": int(inst.last_check_ns),
        "last_confirmed_ns": int(inst.last_confirmed_ns),
        "last_detection_ns": int(inst.last_detection_ns),
        "negative_count": int(inst.negative_count),
        "last_negative_ns": int(inst.last_negative_ns),
        "geometry_version": int(inst.geometry_version),
        "absent_frame_count": int(inst.absent_frame_count),
        "bbox_truncated": bool(inst.bbox_truncated),
        "pending_reference": _pack_value(inst.pending_reference),
        "display_reference": _pack_ref(inst.display_reference),
        "reference_evidence": _pack_value(inst.reference_evidence),
        "anchor_reference": _pack_ref(inst.anchor_reference),
        "immediate_reference": _pack_ref(inst.immediate_reference),
        "immediate_reference_evidence": _pack_value(inst.immediate_reference_evidence),
    }


def _unpack_global(data: dict[str, Any]) -> Any:
    from falhv2.map_maintainer.object.tracking.instance_manager import GlobalInstance
    return GlobalInstance(
        global_id=int(data["global_id"]),
        candidate_id=int(data["candidate_id"]),
        registered_ns=int(data["registered_ns"]),
        bbox=_unpack_obb(data["bbox"]),
        references=[_unpack_ref(r) for r in data.get("references", ())],
        position_state=str(data.get("position_state", "present")),
        visibility=str(data.get("visibility", "insufficient")),
        last_check_ns=int(data.get("last_check_ns", 0)),
        last_confirmed_ns=int(data.get("last_confirmed_ns", 0)),
        last_detection_ns=int(data.get("last_detection_ns", 0)),
        negative_count=int(data.get("negative_count", 0)),
        last_negative_ns=int(data.get("last_negative_ns", 0)),
        geometry_version=int(data.get("geometry_version", 1)),
        absent_frame_count=int(data.get("absent_frame_count", 0)),
        bbox_truncated=bool(data.get("bbox_truncated", False)),
        pending_reference=_unpack_value(data.get("pending_reference")),
        display_reference=_unpack_ref(data.get("display_reference")),
        reference_evidence=_unpack_value(data.get("reference_evidence") or {}),
        anchor_reference=_unpack_ref(data.get("anchor_reference")),
        immediate_reference=_unpack_ref(data.get("immediate_reference")),
        immediate_reference_evidence=_unpack_value(data.get("immediate_reference_evidence") or {}),
    )


def encode_tracker(manager: Any) -> bytes:
    """Serialize tracked global instances into a portable, pickle-free msgpack+zlib blob."""
    payload = {
        "version": CHECKPOINT_VERSION,
        "globals": [_pack_global(inst) for inst in manager.globals.values()],
        "next_global_id": int(manager.next_global_id),
        "next_candidate_id": int(manager.next_candidate_id),
        "identity_step": int(manager._identity_step),
    }
    return zlib.compress(msgpack.packb(payload, use_bin_type=True), level=1)


def restore_tracker(manager: Any, blob: bytes) -> int:
    """Restore tracked global instances from a portable checkpoint blob."""
    data = msgpack.unpackb(zlib.decompress(blob), raw=False)
    if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported object checkpoint version: {data.get('version') if isinstance(data, dict) else type(data)}")
    items = data.get("globals")
    if not isinstance(items, list):
        raise ValueError("Invalid object checkpoint payload")
    globals_map = {}
    for entry in items:
        inst = _unpack_global(entry)
        globals_map[inst.global_id] = inst
    manager.globals = globals_map
    manager.next_global_id = max(int(data["next_global_id"]), max(globals_map, default=0) + 1)
    manager.next_candidate_id = int(data["next_candidate_id"])
    manager._identity_step = int(data["identity_step"])
    return len(globals_map)
