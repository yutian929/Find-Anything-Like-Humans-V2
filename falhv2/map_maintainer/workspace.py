"""Select and archive complete L3 map directories."""

from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

from falhv2.paths import resolve_path, runtime_root

DEFAULT_REPLAY_ENDPOINT = "ipc:///tmp/falhv2_recording_replay.ipc"


def maps_root():
    root = runtime_root() / "data/maps"
    if root.resolve() != root:
        raise ValueError(f"Map root must not be a symlink: {root}")
    return root


def selected_directory(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name) or name == "empty":
        raise ValueError("Map names must be 1–80 letters, digits, dots, underscores or dashes and cannot be 'empty'")
    root = maps_root()
    path = root / "archives" / name
    if path.resolve() != path:
        raise ValueError(f"Map archive must not use symlinks: {path}")
    return path


def map_paths(l3, directory):
    """Rebase all persistent files, keeping their configured relative layout."""
    root = maps_root()

    def rebase(raw):
        source = resolve_path(raw)
        try:
            relative = source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Map storage must be under {root} to select or archive a workspace") from exc
        if not relative.parts or relative.parts[0] in {"active", "archives"}:
            raise ValueError(f"Configure map paths relative to {root}, without active or archives: {source}")
        path = directory / relative
        if path.resolve() != path:
            raise ValueError(f"Map storage must not use symlinks: {path}")
        return str(path)

    return {
        **l3,
        "maps": {key: rebase(path) for key, path in l3["maps"].items()},
        "object_map": {
            **l3["object_map"],
            "map_database": {**l3["object_map"]["map_database"],
                             "path": rebase(l3["object_map"]["map_database"]["path"])},
        },
    }


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False, encoding="utf-8") as stream:
        pending = Path(stream.name)
        try:
            json.dump(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def exclusive(path, error):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(error) from exc
        yield


def workspace_lock():
    return exclusive(maps_root() / ".workspace.lock", "Another map daemon or archive operation is active")


def _legacy_entries(l3):
    root = maps_root()
    # Use the same complete layout that selection can rebase. The default
    # checkpoint owns its evidence folder and may share its top-level directory.
    mapped = map_paths(l3, root)
    maps = mapped["maps"]
    checkpoint = Path(mapped["object_map"]["map_database"]["path"])
    from falhv2.map_maintainer.object_map.instance_mapping.storage.evidence import evidence_dir

    files = [Path(maps["object_db"]), Path(maps["snapshot_db"]), checkpoint]
    paths = [Path(maps["snapshots_dir"]), evidence_dir(checkpoint),
             files[1].with_name(files[1].name + ".plan-changed")]
    paths.extend(path.with_name(path.name + suffix) for path in files
                 for suffix in ("", "-wal", "-shm", "-journal"))
    return sorted({path.relative_to(root).parts[0] for path in paths
                   if path.exists() or path.is_symlink()})


def _finish_legacy_archive():
    root = maps_root()
    pending = root / ".archive-pending"
    intent = pending / "intent.json"
    if not pending.is_dir():
        return
    if intent.exists():
        data = json.loads(intent.read_text())
        target = selected_directory(data["name"])
        payload = pending / "payload"
        if payload.exists():
            for name in data["entries"]:
                if Path(name).name != name or name.startswith("."):
                    raise ValueError("Invalid pending archive entry")
                source, destination = root / name, payload / name
                if destination.exists() or destination.is_symlink():
                    if source.exists() or source.is_symlink():
                        raise RuntimeError(f"Archive recovery found both copies of {name}")
                    continue
                source.rename(destination)
            sync_directory(payload)
            sync_directory(root)
            if target.exists():
                raise FileExistsError(target)
            payload.rename(target)
            sync_directory(target.parent)
        elif not target.is_dir():
            raise RuntimeError("Pending map archive has no payload or destination")
        (root / "active").mkdir(exist_ok=True)
        atomic_json(root / ".managed", {"version": 1})
        intent.unlink()
    else:
        # A previous process stopped before committing the move intent, or
        # after removing it. This directory can only hold an empty payload.
        payload = pending / "payload"
        if payload.is_dir():
            payload.rmdir()
    pending.rmdir()
    sync_directory(root)


def archive_default(l3, name=None, *, recover_only=False):
    """Called under the workspace lock after the existing writers are closed."""
    root = maps_root()
    with ExitStack() as locks:
        from falhv2.clear import _running_services

        active = root / "active"
        current = map_paths(l3, active) if active.is_dir() else l3
        obj = resolve_path(current["maps"]["object_db"])
        checkpoint = resolve_path(current["object_map"]["map_database"]["path"])
        for lock in (obj.with_name(obj.name + ".writer.lock"),
                     checkpoint.with_suffix(checkpoint.suffix + ".lock")):
            if lock.parent.is_dir():
                locks.enter_context(exclusive(lock, "Stop the map writer before archiving"))
        if _running_services(runtime_root()):
            raise RuntimeError("Stop FALHv2 services before archiving the default map")
        _finish_legacy_archive()
        if recover_only:
            return None
        legacy = _legacy_entries(l3) if not active.is_dir() else []
        has_data = any(not path.name.endswith(".lock") for path in active.iterdir()) if active.is_dir() else bool(legacy)
        if not has_data:
            if name is not None:
                raise ValueError("The default map contains no data to archive")
            return None
        name = name or datetime.now(timezone.utc).strftime("auto-%Y%m%dT%H%M%S.%fZ")
        target = selected_directory(name)
        if target.exists():
            raise FileExistsError(f"Map archive already exists: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if active.is_dir():
            atomic_json(root / ".managed", {"version": 1})
            map_paths(l3, active)
            active.rename(target)
            sync_directory(target.parent)
            sync_directory(root)
        else:
            pending = root / ".archive-pending"
            (pending / "payload").mkdir(parents=True)
            atomic_json(pending / "intent.json", {"name": name, "entries": legacy})
            _finish_legacy_archive()
        active.mkdir(exist_ok=True)
        sync_directory(root)
        return target


def replay_ipc(endpoint):
    if not endpoint.startswith("ipc:///") or any(mark in endpoint for mark in ("*", "?")):
        raise ValueError("Replay endpoint must be a dedicated absolute ipc:// path")
    return "ipc://" + str(Path(endpoint[6:]).resolve())


def resolve_session(l2, session):
    """Validate source isolation and return the target map directory."""
    source = session.get("source", "live")
    name = session.get("map")
    if source == "replay":
        if not name:
            raise ValueError("--source replay requires --map or --new-map")
        endpoint = replay_ipc(session.get("endpoint", DEFAULT_REPLAY_ENDPOINT))
        live = {str(Path(value[6:]).resolve()) for value in (l2["rpc_endpoint"], l2["stream_endpoint"])}
        if endpoint[6:] in live or endpoint == "ipc:///tmp/rgbd_pose.ipc":
            raise ValueError("Replay endpoint overlaps a live robot endpoint")
        if session.get("delivery", "realtime") not in {"realtime", "ack"}:
            raise ValueError("Replay delivery must be realtime or ack")
    elif source != "live":
        raise ValueError("Source must be live or replay")
    if name and name != "empty":
        directory = selected_directory(name)
        if not directory.is_dir():
            raise FileNotFoundError(f"Map archive does not exist: {name}. Use --new-map {name} to create it")
        return directory
    active = maps_root() / "active"
    if active.is_symlink():
        raise ValueError(f"Default map must not be a symlink: {active}")
    if (maps_root() / ".archive-pending").exists() and name != "empty":
        raise RuntimeError("Map archive is incomplete. Run 'falhv2 map recover' before starting")
    if active.is_dir() or (maps_root() / ".managed").exists() or name == "empty":
        return active
    return None
