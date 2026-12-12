"""Installed `falhv2` CLI — robot-independent operations for the 5-layer architecture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from urllib.request import urlopen

from falhv2.config import default_config_path

DASHBOARD_URL = "http://127.0.0.1:18766/"

HELP_TEXT = """usage: falhv2 [--config PATH] <command> [args...]

Robot-independent dual-map object search CLI.

Core services & maps:
  status                    Show object.db / snapshot.db summary and service health
  map-daemon                Maintain the object and snapshot maps
  map archive               Archive the current default map
  map-reset                 Reset object map and checkpoint (--all also clears snapshot.db)
  valen-serve               Start local Valen VLM visual-search server
  dashboard                 Show the running dashboard URL
  dashboard-serve            Start read-only dual-map web console

L4 capabilities:
  plan-anchors              Plan observation anchors from 2D grid + 3D objects
  list-anchors              List planned anchor views and freshness status
  visual-search <query>     Search anchor snapshots with Valen VLM (alias: valen-search)
  instant-search <query>    Locate a target with Valen on one fresh L2 RGB-D frame
  vector-search <query>     Query configured vector service when installed (alias: vector-query)
  navigate                  Navigate to an anchor (--station/--yaw) or (--x/--y/--yaw-deg)
  pose                      Query current robot pose in map frame

L5 HTTP API & developer tools:
  api-serve                 Serve the HTTP search API
  cmd <instruction>         Run natural-language instruction via L5 AgentDecisionEngine
  live-map                 Read current L2 grid and camera calibration
  tool-schemas              Print OpenAI-compatible L4 tool schemas
  tool-call                 Invoke an L4 tool by name with JSON arguments

Options:
  --config PATH             Override falhv2.yaml path (default: configs/falhv2.yaml)
  -h, --help                Show this help message (use `falhv2 <command> --help` for details)
"""


def _extract_global_config(argv: list[str]) -> tuple[Path, list[str]]:
    cfg = default_config_path()
    rest: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--config" and i + 1 < len(argv):
            cfg = Path(argv[i + 1])
            i += 2
            continue
        if tok.startswith("--config="):
            cfg = Path(tok.split("=", 1)[1])
            i += 1
            continue
        rest.append(tok)
        i += 1
    return cfg, rest


def _run_cmd(argv: list[str], cfg_path: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="falhv2 cmd",
        description="Execute a natural-language instruction via L5 AgentDecisionEngine.",
    )
    parser.add_argument("instruction", nargs="+", help="Natural-language instruction, e.g. 帮我找蓝色马克杯")
    args = parser.parse_args(argv)
    instruction = " ".join(args.instruction).strip()
    from falhv2.config import load_config
    from falhv2.agent import StubAgentDecisionEngine, UnconfiguredAgentError

    load_config(cfg_path)
    try:
        result = StubAgentDecisionEngine().run(instruction, capabilities=None)
    except UnconfiguredAgentError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _run_map_reset(cfg_path: Path, argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="falhv2 map-reset",
        description="Reset the object map and its checkpoint (and optionally snapshot.db).",
    )
    parser.add_argument("--all", action="store_true", help="Also clear anchor plans and snapshots in snapshot.db")
    args = parser.parse_args(argv)
    from falhv2.capabilities.registry import CapabilityRegistry

    reg = CapabilityRegistry(cfg_path)
    result = reg.reset_maps(reset_snapshots=bool(args.all))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _show_dashboard(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="falhv2 dashboard", description="Show the running dashboard URL")
    parser.parse_args(argv)
    try:
        with urlopen(DASHBOARD_URL + "api/health", timeout=3.0) as response:
            online = response.status == 200 and json.load(response).get("status") == "ok"
    except (OSError, ValueError, TypeError):
        online = False
    if not online:
        print("Dashboard is not running. Start it with: bash falhv2.sh up", file=sys.stderr)
        return 1
    print(f"Dashboard: {DASHBOARD_URL}")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cfg_path, args = _extract_global_config(raw_argv)

    if not args or args[0] in ("-h", "--help"):
        print(HELP_TEXT)
        return 0 if args else 2

    cmd, remainder = args[0], args[1:]

    if cmd == "map-daemon":
        from falhv2.map_maintainer.daemon import main as daemon_main
        return daemon_main(["--config", str(cfg_path), *remainder])

    if cmd == "dashboard-serve":
        from falhv2.interfaces.web.app import main as dashboard_main
        return dashboard_main(["--config", str(cfg_path), *remainder])

    if cmd == "api-serve":
        from falhv2.interfaces.search_api import main as api_main
        return api_main(["--config", str(cfg_path), *remainder])

    if cmd == "dashboard":
        return _show_dashboard(remainder)

    if cmd == "map":
        from falhv2.map_maintainer.session import main as maps_main
        if remainder[:1] == ["prepare"]:
            print("Use falhv2.sh up to prepare a service session", file=sys.stderr)
            return 2
        return maps_main(["--config", str(cfg_path), *remainder])

    if cmd == "map-reset":
        return _run_map_reset(cfg_path, remainder)

    if cmd == "cmd":
        return _run_cmd(remainder, cfg_path)

    command_aliases = {"visual-search": "valen-search", "vector-search": "vector-query"}
    mapped = command_aliases.get(cmd, cmd)
    if mapped in ("valen-search", "vector-query", "instant-search") and remainder and not remainder[0].startswith("-"):
        remainder = ["--query", remainder[0], *remainder[1:]]

    from falhv2.capabilities.cli import main as capability_main
    return capability_main(["--config", str(cfg_path), mapped, *remainder])


if __name__ == "__main__":
    raise SystemExit(main())
