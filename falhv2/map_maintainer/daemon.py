"""Robot-independent L3 map-daemon entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

from falhv2.config import default_config_path, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="falhv2 map-daemon",
        description="Run the L3 object-map maintainer when an algorithm is installed.",
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reset-objects", dest="reset_objects", action="store_true", default=None,
                       help="Request a fresh object map at startup")
    group.add_argument("--keep-objects", dest="reset_objects", action="store_false",
                       help="Request comparison against the saved object map")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    app = load_config(args.config).capability_config()
    if args.reset_objects is not None:
        app.setdefault("map_maintainer", {})["reset_objects_on_start"] = args.reset_objects
    if args.max_frames is not None:
        app.setdefault("map_maintainer", {})["max_frames"] = args.max_frames
    from falhv2.map_maintainer.object_map.maintainer import run_daemon
    return run_daemon(app)


if __name__ == "__main__":
    raise SystemExit(main())
