"""Installed `falhv2` command, with stable robot-neutral operations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from falhv2.paths import config_path


DEFAULT_CONFIG = config_path("falhv2.yaml")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        parser = argparse.ArgumentParser(prog="falhv2")
        parser.add_argument("command", nargs="?", help="status, map-daemon, plan-anchors, list-anchors, visual-search, vector-search, navigate, cmd")
        parser.print_help()
        return 0 if argv else 2
    if argv[0] == "map-daemon":
        from falhv2.map_maintainer.daemon import main as daemon_main
        return daemon_main(argv[1:])
    if argv[0] == "cmd":
        print("AgentDecisionEngine is not configured; use L4 commands until an LLM is connected", file=sys.stderr)
        return 3

    command_aliases = {"visual-search": "valen-search", "vector-search": "vector-query"}
    command = command_aliases.get(argv[0], argv[0])
    remainder = argv[1:]
    if command in ("valen-search", "vector-query") and remainder and not remainder[0].startswith("-"):
        remainder = ["--query", remainder[0], *remainder[1:]]

    from falhv2.capabilities.legacy_cli import main as legacy_main
    return legacy_main(["--config", str(DEFAULT_CONFIG), command, *remainder])


if __name__ == "__main__":
    raise SystemExit(main())
