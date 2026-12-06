"""Snapshot-map view over the two-database coordinator."""

from falhv2.map_maintainer.storage.world_store import WorldDatabase


class SnapshotMapStore(WorldDatabase):
    def __init__(self, object_db_path, snapshot_db_path, snapshots_dir=None):
        super().__init__(object_db_path, snapshots_dir=snapshots_dir,
                         snapshot_db_path=snapshot_db_path)
