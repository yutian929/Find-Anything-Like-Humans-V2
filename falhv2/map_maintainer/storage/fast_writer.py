"""Reset the independent object and snapshot stores for a new run."""
from __future__ import annotations

import shutil
from pathlib import Path

from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore


def reset_dual_map_storage(objects: ObjectMapStore, snapshots: SnapshotMapStore,
                           checkpoint_path: Path | None = None) -> None:
    for db_path in (objects.path, snapshots.snapshot_path, checkpoint_path):
        if db_path is None:
            continue
        for suffix in ("", "-wal", "-shm", "-journal"):
            db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)
    snapshots.plan_change_path.unlink(missing_ok=True)
    if snapshots.snapshots_dir.exists():
        shutil.rmtree(snapshots.snapshots_dir)
