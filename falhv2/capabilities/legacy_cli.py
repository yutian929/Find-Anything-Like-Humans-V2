#!/usr/bin/env python3
"""Compatibility CLI for offline planning and earlier command names.

Examples:
  # Check unified world.sqlite3 & service status
  python -m falhv2 status

  # Start Fast System daemon (in `conda activate map`)
  python -m falhv2 fast-daemon

  # Start persistent Valen CUDA HTTP server (in `conda activate falhv2`)
  python -m falhv2 valen-serve

  # One-shot sync of live ROS2 /map + /head_cam calibration into world.sqlite3
  python -m falhv2 sync-ros-map

  # Plan observation anchors from world.sqlite3
  python -m falhv2 plan-anchors

  # Search snapshots with Valen (primary post-retrieval)
  python -m falhv2 valen-search --query "蓝色马克杯"

  # Query live Fast System SigLIP2 vectors (independent vector search)
  python -m falhv2 vector-query --query "蓝色马克杯"

  # Navigate robot to an anchor (or dry-run check)
  python -m falhv2 navigate --station 0 --yaw 3 --dry-run

  # Inspect / invoke LLM Function-Calling tools directly
  python -m falhv2 tool-schemas
  python -m falhv2 tool-call get_world_status
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from falhv2.paths import config_path, runtime_root


REPO_ROOT = runtime_root()
DEFAULT_SLOW_CONFIG = config_path("legacy_capabilities.yaml")
DEFAULT_FAST_CONFIG = config_path("perception.yaml")


def _print_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _legacy_task_cli(argv: list[str]) -> int:
    """Backwards-compatible support for legacy `--task <name>` invocations."""
    from falhv2.capabilities.anchor_planning.legacy_config import load_config

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--task", required=True)
    opts, remaining = parser.parse_known_args(argv)
    config = load_config(opts.config)
    task = opts.task
    if task == "anchors-plan":
        from falhv2.capabilities.anchor_planning.cli import main as run
        return run(remaining, config)
    if task == "safe-regions":
        from falhv2.capabilities.anchor_planning.regions_extractor import main as run
        return run(
            remaining,
            scene_path=config.MAP_PATH,
            robot_path=config.ROBOT_PATH,
            output_path=config.SAFE_REGIONS_PATH,
            svg_path=config.SAFE_REGIONS_SVG_PATH,
        )
    if task == "map-editor":
        from falhv2.map_maintainer.visualization.map_editor import main as run
        return run(remaining, page_path=config.EDITOR_PAGE, map_path=config.MAP_PATH)
    if task == "camera-parameters":
        from falhv2.map_maintainer.visualization.camera_parameters import main as run
        return run(remaining, output_path=config.CAMERA_EXPORT_PATH, camera_path=config.CAMERA_PATH)
    if task == "find-object":
        from falhv2.capabilities.visual_search.offline_search.cli import search
        return search(
            remaining,
            store=config.SNAPSHOT_STORE,
            endpoint=config.VALEN_ENDPOINT,
            model=config.VALEN_MODEL,
            output=config.OUTPUT_DIR / "searches",
        )
    raise ValueError(f"Unknown legacy task: {task}")


def plan(scene, robot_config, camera_config, **options):
    """Preserved Python API entry point for direct offline scene planning."""
    from falhv2.capabilities.anchor_planning.planning import plan as plan_scene
    from falhv2.capabilities.anchor_planning.legacy_config import load_config

    if options.get("project_config") is None:
        options["project_config"] = load_config()
    return plan_scene(scene, robot_config, camera_config, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="falhv2",
        description="FALHv2 Unified Fast/Slow Mapping, Valen Post-Retrieval & Agent Tool CLI",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SLOW_CONFIG, help="Path to configs/legacy_capabilities.yaml")
    parser.add_argument("--world-db", type=Path, default=None, help="Override path to world.sqlite3")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show world.sqlite3 state (grid, objects, anchors, snapshots) and service health")

    p_sync = sub.add_parser("sync-ros-map", help="One-shot sync of live ROS2 /map + /head_cam calibration into world.sqlite3")
    p_sync.add_argument("--timeout-s", type=float, default=5.0)

    p_imp = sub.add_parser("import-scene", help="Import an offline scene JSON (grid + objects) into world.sqlite3")
    p_imp.add_argument("--scene", type=Path, required=True)

    p_fast = sub.add_parser("fast-daemon", help="Run Fast System 3D perception & dual-map daemon (conda env `falhv2`)")
    p_fast.add_argument("--fast-config", type=Path, default=DEFAULT_FAST_CONFIG)
    p_fast.add_argument("--max-frames", type=int, default=None)
    p_fast.add_argument("--no-ros-bridge", action="store_true")
    p_fast.add_argument("--rerun-mode", choices=("off", "connect", "spawn", "save"), default=None)

    p_vserve = sub.add_parser("valen-serve", help="Run persistent Native CUDA Valen /v1/decisions server (use in conda env `falhv2`)")
    p_vserve.add_argument("--host", default="127.0.0.1")
    p_vserve.add_argument("--port", type=int, default=18765)
    p_vserve.add_argument("--model-id", default="Valen-Team/Valen-Decision-1.5-0.8B")
    p_vserve.add_argument("--hf-home", default="/home/realman/ssd/models_weights/huggingface")
    p_vserve.add_argument("--device", default="cuda")

    p_plan = sub.add_parser("plan-anchors", help="Plan optimal anchor skeleton from world.sqlite3 and publish back to SQLite")
    p_plan.add_argument("--yaw-step-deg", type=float, default=None)
    p_plan.add_argument("--selection-time-limit-s", type=float, default=None)
    p_plan.add_argument("--no-export", action="store_true")

    p_list = sub.add_parser("list-anchors", help="List planned anchor views and freshness status (unvisited/fresh/stale)")
    p_list.add_argument("--status", choices=("unvisited", "fresh", "stale"), default=None)

    p_valen = sub.add_parser("valen-search", help="Primary search: run two-stage Valen VLM search over world.sqlite3 snapshots")
    p_valen.add_argument("--query", "-q", required=True, help="Target object description")
    p_valen.add_argument("--predicate-min", type=float, default=None)
    p_valen.add_argument("--bbox-min", type=float, default=None)

    p_vec = sub.add_parser("vector-query", help="Independent Fast-System search: query live SigLIP2 object embeddings")
    p_vec.add_argument("--query", "-q", required=True, help="Target object description")
    p_vec.add_argument("--top-k", type=int, default=None)
    p_vec.add_argument("--threshold", type=float, default=None)
    p_vec.add_argument("--use-templates", action="store_true")
    p_vec.add_argument("--include-absent", action="store_true")
    p_vec.add_argument("--include-candidates", action="store_true")

    sub.add_parser("pose", help="Read live L2 robot base pose (map <- base_footprint) and speed via ROS2")

    p_nav = sub.add_parser("navigate", help="Navigate L2 robot to a planned anchor (--station/--yaw) or map pose (--x/--y/--yaw-deg)")
    p_nav.add_argument("--station", type=int, default=None)
    p_nav.add_argument("--yaw", type=int, default=None)
    p_nav.add_argument("--x", type=float, default=None)
    p_nav.add_argument("--y", type=float, default=None)
    p_nav.add_argument("--yaw-deg", type=float, default=None)
    p_nav.add_argument("--timeout-s", type=float, default=None)
    p_nav.add_argument("--no-wait-snapshot", action="store_true")
    p_nav.add_argument("--dry-run", action="store_true")

    p_find = sub.add_parser("active-find", help="Run deterministic closed-loop find workflow (snapshots -> plan -> optional patrol)")
    p_find.add_argument("--query", "-q", required=True)
    p_find.add_argument("--allow-navigation", action="store_true", help="Drive robot to unvisited/stale anchors if not yet found")
    p_find.add_argument("--dry-run-nav", action="store_true", help="Test navigation readiness without moving chassis")
    p_find.add_argument("--max-visits", type=int, default=10)
    p_find.add_argument("--no-auto-plan", action="store_true")

    sub.add_parser("tool-schemas", help="Print OpenAI Function-Calling JSON schemas for all Agent tools")

    p_call = sub.add_parser("tool-call", help="Invoke an Agent tool by name with a JSON object")
    p_call.add_argument("tool_name")
    p_call.add_argument("--args", default="{}", help="JSON object string of tool arguments")

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argv = sys.argv[1:] if argv is None else list(argv)

    # Preserve backwards compatibility if invoked with empty argv or legacy `--task ...`
    if not argv:
        return _legacy_task_cli(["--task", "anchors-plan"])
    if "--task" in argv:
        return _legacy_task_cli(argv)

    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if cmd == "fast-daemon":
        from falhv2.map_maintainer.object.maintainer import main as run_fast

        fast_argv = ["--config", str(args.fast_config)]
        if args.world_db is not None:
            fast_argv.extend(["--world-db", str(args.world_db)])
        if args.max_frames is not None:
            fast_argv.extend(["--max-frames", str(args.max_frames)])
        if args.no_ros_bridge:
            fast_argv.append("--no-ros-bridge")
        if args.rerun_mode is not None:
            fast_argv.extend(["--rerun-mode", args.rerun_mode])
        return run_fast(fast_argv)

    from falhv2.agent import OPENAI_TOOL_SCHEMAS, SearchAgentToolkit, run_active_find

    if cmd == "tool-schemas":
        _print_json(OPENAI_TOOL_SCHEMAS)
        return 0

    if cmd == "valen-serve":
        from falhv2.capabilities.visual_search.cuda_server import serve_valen_cuda

        return serve_valen_cuda(
            host=args.host,
            port=args.port,
            hf_model_id=args.model_id,
            hf_home=args.hf_home,
            device=args.device,
        )

    toolkit = SearchAgentToolkit(args.config, world_db_override=args.world_db)

    if cmd == "status":
        _print_json(toolkit.get_world_status())
    elif cmd == "sync-ros-map":
        _print_json(toolkit.sync_ros_map(timeout_s=args.timeout_s))
    elif cmd == "import-scene":
        _print_json(toolkit.import_scene(args.scene))
    elif cmd == "plan-anchors":
        _print_json(
            toolkit.plan_anchors(
                yaw_step_deg=args.yaw_step_deg,
                selection_time_limit_s=args.selection_time_limit_s,
                export_artifacts=not args.no_export,
            )
        )
    elif cmd == "list-anchors":
        _print_json(toolkit.list_anchors(status_filter=args.status))
    elif cmd == "valen-search":
        _print_json(
            toolkit.valen_search(
                args.query,
                predicate_min=args.predicate_min,
                bbox_min=args.bbox_min,
            )
        )
    elif cmd == "vector-query":
        _print_json(
            toolkit.vector_query(
                args.query,
                top_k=args.top_k,
                threshold=args.threshold,
                use_templates=args.use_templates,
                include_absent=args.include_absent,
                include_candidates=args.include_candidates,
            )
        )
    elif cmd == "pose":
        _print_json(toolkit.get_robot_pose())
    elif cmd == "navigate":
        _print_json(
            toolkit.navigate_to(
                station_index=args.station,
                yaw_index=args.yaw,
                x=args.x,
                y=args.y,
                yaw_deg=args.yaw_deg,
                timeout_s=args.timeout_s,
                wait_for_snapshot=not args.no_wait_snapshot,
                dry_run=args.dry_run,
            )
        )
    elif cmd == "active-find":
        _print_json(
            run_active_find(
                toolkit,
                args.query,
                allow_navigation=args.allow_navigation,
                auto_plan=not args.no_auto_plan,
                max_visits=args.max_visits,
                dry_run_nav=args.dry_run_nav,
            )
        )
    elif cmd == "tool-call":
        _print_json(toolkit.dispatch_tool(args.tool_name, args.args))
    else:
        parser.error(f"Unknown command: {cmd}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
