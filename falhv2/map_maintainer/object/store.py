"""Object map storage and atomically committed tracker galleries."""

from __future__ import annotations

import pickle
import zlib
from typing import Any

from falhv2.map_maintainer.storage.world_store import WorldDatabase


CHECKPOINT_VERSION = 1


class ObjectMapStore(WorldDatabase):
    def __init__(self, object_db_path, snapshot_db_path, object_refs_dir=None):
        super().__init__(object_db_path, snapshot_db_path=snapshot_db_path,
                         object_refs_dir=object_refs_dir)


def encode_tracker(manager: Any) -> bytes:
    """Serialize bounded global galleries for an immutable reference generation.

    This local checkpoint is trusted data, not an interchange format. Never load
    it from an untrusted source.
    """
    payload = {"version": CHECKPOINT_VERSION, "globals": manager.globals,
               "next_global_id": manager.next_global_id,
               "next_candidate_id": manager.next_candidate_id,
               "identity_step": manager._identity_step}
    return zlib.compress(pickle.dumps(payload, protocol=5), level=1)


def restore_tracker(manager: Any, blob: bytes) -> int:
    data = pickle.loads(zlib.decompress(blob))
    if data.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported object reference checkpoint version")
    globals_map = data["globals"]
    if not isinstance(globals_map, dict):
        raise ValueError("Invalid object reference checkpoint")
    manager.globals = globals_map
    manager.next_global_id = max(int(data["next_global_id"]), max(globals_map, default=0) + 1)
    manager.next_candidate_id = int(data["next_candidate_id"])
    manager._identity_step = int(data["identity_step"])
    return len(globals_map)
