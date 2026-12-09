"""Robot-independent L3 map-daemon entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

from falhv2.config import default_config_path, load_config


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
    args = parser.parse_args(argv)
    app = load_config(args.config).capability_config()
    if args.reset_dual_map is not None:
        app.setdefault("map_maintainer", {})["reset_dual_map_on_start"] = args.reset_dual_map
    if args.max_frames is not None:
        app.setdefault("map_maintainer", {})["max_frames"] = args.max_frames
    from falhv2.map_maintainer.object_map.maintainer import run_daemon
    return run_daemon(app)


if __name__ == "__main__":
    raise SystemExit(main())
