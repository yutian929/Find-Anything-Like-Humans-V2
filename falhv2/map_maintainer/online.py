"""Two independent L3 consumers of the L2 sensor stream.

The object worker owns object.db and an algorithm plugin. The snapshot worker
owns snapshot.db and uses only RGB-D, measured pose, and the published anchor
plan. Neither worker sends updates to the other.
"""
from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack
import fcntl
import signal
import threading
from typing import Any

import zmq

from falhv2.map_maintainer.object_map.contracts import ObjectMapAlgorithm
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config as load_object_map_config
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.fast_writer import reset_dual_map_storage
from falhv2.paths import resolve_path
from falhv2.robot_adapter.stream import decode_rgbd_pose, decode_slam_grid, parse_rgbd_packet, receive_stream_parts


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
    previous = objects.read_boxes()["boxes"]
    ready = threading.Condition()
    receiver_stop = threading.Event()
    pending = None
    # A grid may arrive slightly before or after the corresponding RGB-D.
    # Keep a bounded history, coalescing heartbeats with the same map stamp.
    grids = {}
    overwritten = 0
    failure = None

    # This watermark survives dequeue, including frames still in inference.
    latest = {}
    progress = getattr(algorithm, "progress", None)
    if isinstance(getattr(progress, "stamp_ns", None), int):
        latest[getattr(progress, "pose_map_id", None) or ""] = progress.stamp_ns

    def receive():
        nonlocal pending, overwritten, failure
        try:
            with _subscribe(endpoint, (b"rgbd.pose", b"slam.grid")) as socket:
                while not stop.is_set() and not receiver_stop.is_set():
                    if not socket.poll(100):
                        continue
                    parts = receive_stream_parts(socket)
                    if not parts:
                        continue
                    if parts[0] == b"slam.grid":
                        try:
                            grid = decode_slam_grid(parts)
                        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                            continue
                        with ready:
                            key = (grid.map_id, grid.timestamp_ns)
                            grids.pop(key, None)
                            grids[key] = grid
                            if len(grids) > 4:
                                grids.pop(next(iter(grids)))
                    elif parts[0] == b"rgbd.pose":
                        try:
                            packet = parse_rgbd_packet(parts)
                        except (ValueError, TypeError, KeyError, OverflowError):
                            continue
                        if packet.timestamp_ns <= latest.get(packet.map_id, 0):
                            continue
                        latest[packet.map_id] = packet.timestamp_ns
                        with ready:
                            if pending is not None:
                                overwritten += 1
                            pending = packet
                            ready.notify()
        except BaseException as exc:
            with ready:
                failure = exc
                ready.notify()

    processed = 0
    on_idle = getattr(algorithm, "on_idle", None)
    report_overwrites = getattr(algorithm, "report_input_overwrites", None)
    receiver = threading.Thread(target=receive, name="l3-object-input")
    receiver.start()
    try:
        while not stop.is_set() and (max_frames is None or processed < max_frames):
            if on_idle is not None:
                on_idle()
            with ready:
                ready.wait_for(lambda: pending is not None or failure is not None or stop.is_set(), timeout=0.1)
                if failure is not None:
                    raise failure
                if pending is None or stop.is_set():
                    continue
                packet, pending = pending, None
                total_overwritten = overwritten
                current_grid = max(
                    (g for g in grids.values() if g.map_id == packet.map_id and g.timestamp_ns <= packet.timestamp_ns),
                    key=lambda g: g.timestamp_ns, default=None,
                )
            frame = packet.decode()
            if report_overwrites is not None:
                report_overwrites(total_overwritten)
            update = algorithm.process_frame(frame, current_grid, previous)
            if update is None:
                continue
            objects.replace_boxes(update, map_id=frame.map_id)
            previous = list(update["boxes"])
            processed += 1
    finally:
        receiver_stop.set()
        receiver.join()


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
            parts = receive_stream_parts(socket)
            # Drain the stream, but avoid converting full images for an empty plan.
            # Bounded runs still count only successfully decoded frames.
            if max_frames is None and not maintainer.has_views():
                continue
            try:
                frame = decode_rgbd_pose(parts)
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
    with lock_path.open("a+b") as lock_file, ExitStack() as lifecycle:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another L3 map writer is already active") from exc
        stop = threading.Event()
        if threading.current_thread() is threading.main_thread():
            previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: stop.set())
            lifecycle.callback(signal.signal, signal.SIGTERM, previous_sigterm)
        if stop.is_set():
            return 0
        if cfg["map_maintainer"]["reset_dual_map_on_start"]:
            checkpoint = (load_object_map_config(cfg["object_map"], models_dir=cfg.get("models_dir")).map_database.path
                          if "object_map" in cfg else None)
            reset_dual_map_storage(objects, snapshots, checkpoint)
        if isinstance(algorithm, AbstractContextManager):
            lifecycle.enter_context(algorithm)
        objects.start_session()
        snapshots.ensure_initialized()
        session = cfg.get("map_session") or {}
        if session.get("source") == "replay":
            from falhv2.map_maintainer.replay import run_replay

            try:
                run_replay(session, algorithm, objects, snapshots, cfg["snapshot_maintainer"], stop)
            except KeyboardInterrupt:
                stop.set()
            return 0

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
        print("Live mapping ready", flush=True)
        try:
            while any(thread.is_alive() for thread in threads):
                if stop.wait(0.1):
                    break
        except KeyboardInterrupt:
            stop.set()
        finally:
            stop.set()
            for thread in threads:
                thread.join()
        if failures:
            name, exc = failures[0]
            raise RuntimeError(f"L3 {name} worker failed: {exc}") from exc
    return 0
