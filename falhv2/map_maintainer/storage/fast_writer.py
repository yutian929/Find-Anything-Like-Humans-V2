"""Asynchronous writer routing updates to the two map stores."""
from __future__ import annotations

from collections import deque
from contextlib import closing, contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any, Iterator, Sequence
import uuid

import cv2
import numpy as np

from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    GridData,
    RGBDFrame,
    as_rigid_transform,
    base_xy_yaw_from_transform,
)

from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.sqlite_common import (
    SCHEMA_VERSION, VALID_INSTANCE_STATES, VALID_VIEW_STATUSES, _DDL,
    _instance_to_row, _link_or_copy, _calibration_compatible,
    _planning_scene_compatible, _object_bounds_compatible,
)


class MapWriter:
    """Asynchronous background writer for the Fast System.

    - Coalesces high-frequency instance/grid updates into single-slot latest state.
    - Processes snapshot captures and stale-marking events reliably in FIFO order.
    - Holds a session `.writer.lock` to prevent overlapping Fast System daemons.
    """

    def __init__(
        self,
        db: ObjectMapStore,
        snapshots: SnapshotMapStore,
        *,
        states: Sequence[str] = ("present",),
        map_id: str | None = None,
        reset_instances_on_start: bool = True,
    ):
        self.objects = db
        self.snapshots = snapshots
        self.states = tuple(states)
        self.map_id = map_id
        self._reset_on_start = reset_instances_on_start
        self._cond = threading.Condition()
        self._ready = threading.Event()
        self._pending_grid: GridData | None = None
        self._pending_instances: tuple[dict[str, Any], str | None, dict[str, Any] | None] | None = None
        self._events: deque[tuple[str, Any]] = deque()
        self._closing = False
        self._error: Exception | None = None
        self.session_id: str = ""
        self._thread = threading.Thread(target=self._loop, name="world-fast-writer", daemon=True)
        self._thread.start()
        self._ready.wait()
        self.check()

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"MapWriter failed: {self._error}") from self._error

    def submit_grid(self, grid: GridData) -> None:
        self.check()
        with self._cond:
            self._pending_grid = grid
            self._cond.notify()

    def submit_instances(
        self,
        tracking_snapshot: dict[str, Any],
        *,
        map_id: str | None = None,
        camera_config: dict[str, Any] | None = None,
        checkpoint_blob: bytes | None = None,
    ) -> None:
        self.check()
        with self._cond:
            self._pending_instances = (tracking_snapshot, map_id or self.map_id, camera_config, checkpoint_blob)
            self._cond.notify()

    def enqueue_snapshot(
        self,
        station_index: int,
        yaw_index: int,
        visit_id: str,
        frame: RGBDFrame,
        *,
        xy_tol_m: float = 0.10,
        yaw_tol_deg: float = 10.0,
    ) -> None:
        self.check()
        with self._cond:
            self._events.append(("snapshot", (station_index, yaw_index, visit_id, frame, xy_tol_m, yaw_tol_deg)))
            self._cond.notify()

    def enqueue_stale_marks(self, marks: Sequence[tuple[int, int, str]]) -> None:
        if not marks:
            return
        self.check()
        with self._cond:
            self._events.append(("stale", list(marks)))
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify()
        self._thread.join(timeout=10.0)
        self.check()

    def _loop(self) -> None:
        try:
            self.objects.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.objects.path.with_name(self.objects.path.name + ".writer.lock")
            with lock_path.open("a+b") as lock_file:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f"Another Fast System writer is already active on {self.objects.path}") from exc

                self.session_id = self.objects.start_fast_session(
                    map_id=self.map_id,
                    reset_instances=self._reset_on_start,
                )
                if self._reset_on_start:
                    self.snapshots.mark_all_stale("object_map_reset")
                self.objects.prune_object_refs()
                last_refs_prune = time.monotonic()
                self._ready.set()

                while True:
                    with self._cond:
                        self._cond.wait_for(
                            lambda: (
                                self._pending_grid is not None
                                or self._pending_instances is not None
                                or bool(self._events)
                                or self._closing
                            )
                        )
                        grid = self._pending_grid
                        self._pending_grid = None
                        inst = self._pending_instances
                        self._pending_instances = None
                        event = self._events.popleft() if self._events else None
                        done = self._closing and grid is None and inst is None and event is None

                    if done:
                        break
                    if grid is not None:
                        self.objects.upsert_grid(grid)
                    if inst is not None:
                        snap, mid, cam_cfg, checkpoint_blob = inst
                        self.objects.publish_instances(
                            snap, states=self.states, map_id=mid, camera_config=cam_cfg,
                            checkpoint_blob=checkpoint_blob,
                        )
                        if self.objects.split and time.monotonic() - last_refs_prune >= 30:
                            self.objects.prune_object_refs()
                            last_refs_prune = time.monotonic()
                    if event is not None:
                        kind, payload = event
                        if kind == "snapshot":
                            si, yi, vid, frm, xy_tol, yaw_tol = payload
                            try:
                                res = self.snapshots.record_snapshot(
                                    si, yi, vid, frm, xy_tol_m=xy_tol, yaw_tol_deg=yaw_tol
                                )
                                if res in ("first", "last"):
                                    print(
                                        f"[snapshot_map] captured ({si}, {yi}) -> {res} visit={vid[:8]}",
                                        flush=True,
                                    )
                            except ValueError as exc:
                                print(f"[snapshot_map] skipped ({si}, {yi}): {exc}", flush=True)
                        elif kind == "stale":
                            n = self.snapshots.mark_views_stale(payload)
                            if n > 0:
                                print(f"[snapshot_map] marked {n} anchor view(s) stale", flush=True)
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()
