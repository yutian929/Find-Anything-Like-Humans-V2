"""CLI options and shared configuration for one FALHv2 service session."""

import argparse
import json
import os
from pathlib import Path
import sys

from falhv2.config import default_config_path, load_config
from falhv2.map_maintainer.workspace import (
    DEFAULT_REPLAY_ENDPOINT, archive_default, atomic_json, maps_root, resolve_session,
    selected_directory, workspace_lock,
)


def add_options(parser):
    parser.add_argument("--source", choices=("live", "replay"))
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--map", help="Open an existing archive, or use 'empty' to archive the default and start empty")
    target.add_argument("--new-map", help="Create a new empty named archive")
    parser.add_argument("--replay-endpoint", help="Dedicated replay IPC address")
    parser.add_argument("--replay-delivery", choices=("realtime", "ack"))


def has_options(args):
    return any((args.source, args.map, args.new_map, args.replay_endpoint, args.replay_delivery))


def request(args):
    session = {
        "source": args.source or "live",
        "map": args.map or args.new_map,
        "endpoint": args.replay_endpoint or DEFAULT_REPLAY_ENDPOINT,
        "delivery": args.replay_delivery or "realtime",
    }
    if session["source"] == "live" and (args.replay_endpoint or args.replay_delivery):
        raise ValueError("Replay options require --source replay")
    return session


def prepare(cfg, args):
    """Called under the workspace lock, before any map services start."""
    session = request(args)
    # Validate source and layout before moving any existing data.
    unselected = session if not args.new_map else {**session, "map": "empty"}
    directory = resolve_session(cfg.l2, unselected)
    if directory is not None:
        from falhv2.map_maintainer.workspace import map_paths
        map_paths(cfg.l3, directory)
    if args.new_map:
        path = selected_directory(args.new_map)
        path.mkdir(parents=True, exist_ok=False)
    elif args.map == "empty":
        result = archive_default(cfg.l3)
        if result is not None:
            print(f"Archived default map to {result}", file=sys.stderr)
        root = maps_root()
        (root / "active").mkdir(exist_ok=True)
    return session


def read_config_session(root_path):
    if not (file := os.environ.get("FALHV2_SESSION")):
        return None
    data = json.loads(Path(file).read_text(encoding="utf-8"))
    if data["config"] != str(root_path):
        raise ValueError("FALHV2_SESSION belongs to another root configuration")
    return data["session"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path())
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("--output", type=Path, required=True)
    add_options(setup)
    archive = sub.add_parser("archive")
    archive.add_argument("--name", required=True)
    sub.add_parser("recover")
    args = parser.parse_args(argv)
    try:
        with workspace_lock():
            cfg = load_config(args.config, use_session=False, select_maps=False)
            if args.command == "prepare":
                data = prepare(cfg, args)
                atomic_json(args.output, dict(config=str(cfg.path), session=data))
            elif args.command == "archive":
                print(archive_default(cfg.l3, args.name))
            else:
                archive_default(cfg.l3, recover_only=True)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
