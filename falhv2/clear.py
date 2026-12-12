"""Clear FALHv2 runtime state after its managed services have stopped."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import shutil

from falhv2.config import load_config
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config as load_object_config
from falhv2.map_maintainer.object_map.instance_mapping.storage.evidence import evidence_dir
from falhv2.paths import resolve_path, runtime_root


def _db_files(path: Path) -> list[Path]:
    return [path.with_name(path.name + suffix) for suffix in ("", "-wal", "-shm", "-journal")]


def _within(root: Path, target: Path) -> Path:
    resolved = target.expanduser().resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"Refusing to clear a path outside the FALHv2 runtime root: {target}")
    return resolved


def targets(config_path: Path, include_backups: bool = False) -> tuple[Path, Path, list[Path]]:
    root = runtime_root().resolve()
    config = load_config(config_path, use_session=False)
    maps = config.l3["maps"]
    object_db = _within(root, resolve_path(maps["object_db"]))
    snapshot_db = _within(root, resolve_path(maps["snapshot_db"]))
    snapshot_dir = _within(root, resolve_path(maps["snapshots_dir"]))
    checkpoint = load_object_config(
        config.l3["object_map"], models_dir=config.runtime["models_dir"]
    ).map_database.path
    checkpoint = _within(root, checkpoint)
    output_dir = _within(root, resolve_path(config.runtime["outputs_dir"]))
    live_output = _within(root, resolve_path(config.l3["object_map"]["live"]["output_root"]))

    paths = [*_db_files(object_db), *_db_files(snapshot_db), *_db_files(checkpoint),
             _within(root, evidence_dir(checkpoint)),
             snapshot_db.with_name(snapshot_db.name + ".plan-changed"), snapshot_dir,
             output_dir, live_output]
    legacy_root = root / "data" / "instance_mapping"
    if legacy_root.is_dir():
        paths.extend(child for child in legacy_root.glob("live_*")
                     if child.is_dir() and (child / "map.sqlite3").exists())
    run_dir = root / ".run"
    for service in ("map-daemon", "valen-serve", "dashboard", "api-serve"):
        paths.extend((run_dir / f"{service}.pid", run_dir / f"{service}.log"))
    if include_backups and run_dir.is_dir():
        paths.extend(child for child in run_dir.glob("*backup*") if child.is_dir())

    safe = sorted({_within(root, path) for path in paths}, key=str)
    # A configured output directory can contain another configured output path.
    independent = [path for path in safe if not any(path != parent and path.is_relative_to(parent)
                                                     for parent in safe)]
    return root, object_db.with_name(object_db.name + ".writer.lock"), independent


def _running_services(root: Path) -> list[int]:
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            cwd = (proc / "cwd").resolve()
            if cwd.samefile(root) and "falhv2" in command and any(
                service in command for service in ("map-daemon", "valen-serve", "dashboard-serve", "api-serve")
            ):
                found.append(int(proc.name))
        except (OSError, ValueError):
            continue
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--include-backups", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    root, lock_path, paths = targets(args.config, args.include_backups)
    if args.dry_run:
        print(f"FALHv2 runtime root: {root}")
        print("Clear targets (existing paths marked *):")
        for path in paths:
            print(f"  {'*' if path.exists() or path.is_symlink() else ' '} {path}")
        return 0

    # The L3 daemon holds this lock throughout its lifetime. Keep the lock file
    # itself so another writer cannot acquire a different inode during clear.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("The L3 map writer is still running; clear aborted") from exc
        running = _running_services(root)
        if running:
            raise RuntimeError(f"FALHv2 services are still running (PIDs {running}); clear aborted")
        for path in paths:
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
    print("已清空 FALHv2 运行数据，服务保持停止。如需重新开始，请运行 bash falhv2.sh up。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
