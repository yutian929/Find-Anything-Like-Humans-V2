"""Reset the independent object and snapshot stores for a new run."""
from __future__ import annotations

import shutil
from pathlib import Path

from falhv2.map_maintainer.object_map.instance_mapping.storage.evidence import evidence_dir
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore


def remove_instance_checkpoint(checkpoint_path: Path):
    for suffix in ("", "-wal", "-shm", "-journal"):
        checkpoint_path.with_name(checkpoint_path.name + suffix).unlink(missing_ok=True)
    directory = evidence_dir(checkpoint_path)
    if directory.is_symlink():
        directory.unlink()
    elif directory.exists():
        shutil.rmtree(directory)


def reset_dual_map_storage(objects: ObjectMapStore, snapshots: SnapshotMapStore,
                           checkpoint_path: Path | None = None) -> None:
    if checkpoint_path is not None:
        remove_instance_checkpoint(checkpoint_path)
    for db_path in (objects.path, snapshots.snapshot_path):
        for suffix in ("", "-wal", "-shm", "-journal"):
            db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)
    snapshots.plan_change_path.unlink(missing_ok=True)
    if snapshots.snapshots_dir.exists():
        shutil.rmtree(snapshots.snapshots_dir)
