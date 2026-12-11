"""Robot-independent L3 map-daemon entry point."""
from __future__ import annotations

import argparse
from pathlib import Path
import os

from falhv2.config import default_config_path, load_config
from falhv2.map_maintainer.session import add_options, has_options, prepare, request
from falhv2.map_maintainer.workspace import workspace_lock


def _parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="falhv2 map-daemon",
        description="Run the L3 object-map maintainer when an algorithm is installed.",
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reset-dual-map", dest="reset_dual_map", nargs="?", const=True,
                       default=None, type=_parse_bool,
                       help="Delete and recreate both map databases and all snapshot files at startup")
    group.add_argument("--keep-dual-map", dest="reset_dual_map", action="store_false",
                       help="Keep both persisted maps and snapshot files at startup")
    parser.add_argument(
        "--max-frames", type=int,
        help="Exit after the object-map and snapshot workers each process this many frames",
    )
    add_options(parser)
    args = parser.parse_args(argv)
    if has_options(args) and os.environ.get("FALHV2_SESSION"):
        parser.error("Pass launch options directly or use FALHV2_SESSION")
    try:
        if args.max_frames is not None and args.max_frames <= 0:
            parser.error("--max-frames must be positive")
        with workspace_lock():
            return _run(args, parser)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


def _run(args, parser):
    if has_options(args):
        requested = request(args)
        if args.reset_dual_map:
            parser.error("Use --map empty or --new-map instead of --reset-dual-map in a selected session")
        if requested["source"] == "replay" and args.max_frames is not None:
            parser.error("Use the publisher to select the replay range")
        base = load_config(args.config, use_session=False, select_maps=False)
        session = prepare(base, args)
        cfg = load_config(args.config, session=session)
    else:
        cfg = load_config(args.config)
    app = cfg.capability_config()
    if cfg.session and cfg.session.get("map"):
        if args.reset_dual_map:
            parser.error("Use --map empty or --new-map instead of --reset-dual-map in a selected session")
        app["map_maintainer"]["reset_dual_map_on_start"] = False
    if cfg.session and cfg.session.get("source") == "replay" and args.max_frames is not None:
        parser.error("Use the publisher to select the replay range")
    if args.reset_dual_map is not None:
        app.setdefault("map_maintainer", {})["reset_dual_map_on_start"] = args.reset_dual_map
    if args.max_frames is not None:
        app.setdefault("map_maintainer", {})["max_frames"] = args.max_frames
    from falhv2.map_maintainer.object_map.maintainer import run_daemon
    return run_daemon(app)


if __name__ == "__main__":
    raise SystemExit(main())
