"""Focused facade for L3 Snapshot Map (`snapshot.db`) persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from falhv2.map_maintainer.storage.world_store import WorldDatabase


class SnapshotMapStore:
    """Focused facade for L3 Anchor Snapshot Map (`snapshot.db`)."""

    def __init__(self, object_db_path: str | Path, snapshot_db_path: str | Path,
                 snapshots_dir: str | Path | None = None):
        self._db = WorldDatabase(
            object_db_path,
            snapshots_dir=snapshots_dir,
            snapshot_db_path=snapshot_db_path,
        )

    @property
    def db_path(self) -> Path:
        return self._db.snapshot_path

    @property
    def coordinator(self) -> WorldDatabase:
        return self._db

    def list_anchor_views(self, status_filter: str | None = None) -> list[dict[str, Any]]:
        return self._db.list_anchor_views(status_filter=status_filter)

    def validate_active_plan(self, *, live_map_id: str | None = None,
                             live_grid_sha256: str | None = None) -> dict[str, Any]:
        return self._db.validate_active_plan(live_map_id=live_map_id, live_grid_sha256=live_grid_sha256)

    def pin_snapshots_for_search(self, **kwargs: Any):
        return self._db.pin_snapshots_for_search(**kwargs)

    def record_snapshot(self, *args: Any, **kwargs: Any) -> str:
        return self._db.record_snapshot(*args, **kwargs)

    def mark_views_stale(self, items: Sequence[tuple[int, int, str]]) -> int:
        return self._db.mark_views_stale(items)

    def reconcile_object_events(self) -> int:
        return self._db.reconcile_object_events()

    def reset_snapshots(self) -> dict[str, Any]:
        return self._db.reset_snapshots()

    def get_summary(self) -> dict[str, Any]:
        return self._db.get_world_summary()
