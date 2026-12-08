"""Two independent L3 consumers of the L2 sensor stream.

The object worker owns object.db and an algorithm plugin. The snapshot worker
owns snapshot.db and uses only RGB-D, measured pose, and the published anchor
plan. Neither worker sends updates to the other.
"""
from __future__ import annotations

import fcntl
import threading
import time
from typing import Any

import zmq

from falhv2.map_maintainer.object_map.contracts import ObjectMapAlgorithm, validate_update
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.fast_writer import reset_dual_map_storage
from falhv2.paths import resolve_path
from falhv2.robot_adapter.stream import decode_rgbd_pose, decode_slam_grid


def _subscribe(endpoint: str, topics: tuple[bytes, ...]) -> zmq.Socket:
    socket = zmq.Context.instance().socket(zmq.SUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVHWM, 2)
    for topic in topics:
        socket.setsockopt(zmq.SUBSCRIBE, topic)
    socket.connect(endpoint)
    return socket


def _object_loop(
    endpoint: str, objects: ObjectMapStore, algorithm: ObjectMapAlgorithm,
    stop: threading.Event, max_frames: int | None,
) -> None:
    previous = objects.list_instances()
    stored_map_id = objects.get_world_summary().get("map_id")
    grid = None
    processed = 0
    with _subscribe(endpoint, (b"rgbd.pose", b"slam.grid")) as socket:
        while not stop.is_set() and (max_frames is None or processed < max_frames):
            if not socket.poll(200):
                continue
            parts = socket.recv_multipart()
            try:
                if parts[0] == b"slam.grid":
                    grid = decode_slam_grid(parts)
                    continue
                frame = decode_rgbd_pose(parts)
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            current_grid = grid if grid is not None and grid.map_id == frame.map_id else None
            if previous and stored_map_id and frame.map_id and frame.map_id != stored_map_id:
                raise RuntimeError("L2 map ID changed; reset both maps before updating saved objects")
            update = algorithm.process_frame(frame, current_grid, previous)
            validate_update(frame, update)
            objects.publish_instances(update, states=("present", "uncertain", "absent"),
                                      map_id=frame.map_id)
            previous = objects.list_instances()
            stored_map_id = frame.map_id or stored_map_id
            processed += 1


def _snapshot_loop(
    endpoint: str, snapshots: SnapshotMapStore, config: dict[str, Any],
    stop: threading.Event, max_frames: int | None,
) -> None:
    maintainer = SnapshotMaintainer(config, snapshots)
    processed = 0
    with _subscribe(endpoint, (b"rgbd.pose",)) as socket:
        while not stop.is_set() and (max_frames is None or processed < max_frames):
            if not socket.poll(200):
                continue
            try:
                frame = decode_rgbd_pose(socket.recv_multipart())
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            maintainer.on_frame(frame)
            processed += 1


def run_parallel_map_daemon(cfg: dict[str, Any], algorithm: ObjectMapAlgorithm) -> int:
    """Start independent object and snapshot workers after explicit plugin setup."""
    paths = cfg["maps"]
    objects = ObjectMapStore(resolve_path(paths["object_db"]))
    snapshots = SnapshotMapStore(
        objects, resolve_path(paths["snapshot_db"]), resolve_path(paths["snapshots_dir"])
    )
    endpoint = str(cfg["robot_adapter"]["stream_endpoint"])
    max_frames = cfg.get("map_maintainer", {}).get("max_frames")
    if max_frames is not None and (type(max_frames) is not int or max_frames <= 0):
        raise ValueError("map_maintainer.max_frames must be a positive integer")
    lock_path = objects.path.with_name(objects.path.name + ".writer.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another L3 map writer is already active") from exc
        if cfg["map_maintainer"]["reset_dual_map_on_start"]:
            reset_dual_map_storage(objects, snapshots)
        objects.start_fast_session()
        snapshots.ensure_initialized()

        stop = threading.Event()
        failures: list[tuple[str, BaseException]] = []

        def worker(name: str, target, *args) -> None:
            try:
                target(*args)
            except BaseException as exc:
                failures.append((name, exc))
                stop.set()

        threads = [
            threading.Thread(target=worker, args=("object_map", _object_loop,
                endpoint, objects, algorithm, stop, max_frames), name="l3-object-map", daemon=True),
            threading.Thread(target=worker, args=("snapshot_map", _snapshot_loop,
                endpoint, snapshots, cfg["snapshot_maintainer"], stop, max_frames),
                name="l3-snapshot-map", daemon=True),
        ]
        for thread in threads:
            thread.start()
        try:
            while any(thread.is_alive() for thread in threads):
                if failures:
                    break
                time.sleep(0.1)
        except KeyboardInterrupt:
            stop.set()
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=5)
        if failures:
            name, exc = failures[0]
            raise RuntimeError(f"L3 {name} worker failed: {exc}") from exc
    return 0
