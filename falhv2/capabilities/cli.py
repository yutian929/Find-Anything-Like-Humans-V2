"""L4 capability command-line interface."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sqlite3
import sys
from urllib.parse import urlparse

from falhv2.config import default_config_path, load_config
from falhv2.paths import resolve_model_path


def _print_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="falhv2",
        description="FALHv2 Unified Fast/Slow Mapping, Valen Post-Retrieval & Agent Tool CLI",
    )
    parser.add_argument("--config", type=Path, default=default_config_path(), help="Path to configs/falhv2.yaml")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show L2 grid, object boxes, snapshots and service health")

    sub.add_parser("live-map", help="Read current L2 grid and camera calibration")

    p_save = sub.add_parser("save-frame", help="Save a new synchronized L2 RGB-D frame and poses",
                            description="Save one live exposure, depth, calibration and poses in a new directory.")
    p_save.add_argument("-o", "--output-dir", type=Path, help="Parent directory (default: outputs/frames)")
    p_save.add_argument("--frame-timeout-s", type=float, default=5.0, help="Wait for a new exposure (default 5 s, max 30)")

    p_vserve = sub.add_parser("valen-serve", help="Run persistent Native CUDA Valen /v1/decisions server (use in conda env `falhv2`)")
    p_vserve.add_argument("--host")
    p_vserve.add_argument("--port", type=int)
    p_vserve.add_argument("--model-id")
    p_vserve.add_argument("--hf-home")
    p_vserve.add_argument("--device")

    p_plan = sub.add_parser("plan-anchors", help="Plan optimal anchor skeleton from current L2 grid and object.db boxes")
    p_plan.add_argument("--yaw-step-deg", type=float, default=None)
    p_plan.add_argument("--selection-time-limit-s", type=float, default=None)
    p_plan.add_argument("--station-spacing-m", type=float, default=None,
                        help="Station sampling in metres (0 for full grid). Local refinement only in object mode.")
    p_plan.add_argument("--dry-run", action="store_true",
                        help="Preview without publishing or touching snapshots. Exports go to anchor_plan_preview.")
    p_plan.add_argument("--no-export", action="store_true", help="Skip only file exports. Use --dry-run to prevent publishing.")
    p_plan.add_argument("--region-scan", type=Path, metavar="DIR",
                        help="Offline convex hull planning from an archived scan only. Never connects or publishes.")
    p_plan.add_argument("--output-dir", type=Path, help="New output directory for --region-scan")

    snap = sub.add_parser("snap", allow_abbrev=False,
                          help="Save a live RGB-D snapshot at the current base pose",
                          description="Stop the robot, then capture here. No motion commands are sent.")
    snap.add_argument("--radius-m", type=float, default=0.25,
                      help="Group with the nearest station within this distance in metres (default 0.25)")
    snap.add_argument("--yaw-tol-deg", type=float, default=10.0,
                      help="Refresh the closest heading within this angle, otherwise add one (default 10)")
    group = snap.add_mutually_exclusive_group()
    group.add_argument("--new", "--new-station", action="store_true", help="Always start a new station")
    group.add_argument("--station", type=int, help="Require this station within --radius-m")
    snap.add_argument("--dry-run", action="store_true", help="Preview grouping without writing the map")
    snap.add_argument("--frame-timeout-s", type=float, default=5.0,
                      help="Wait for an exposure taken after the command (default 5 s, max 30)")

    p_list = sub.add_parser("list-anchors", help="List planned anchor views and freshness status (unvisited/fresh/stale)")
    p_list.add_argument("--status", choices=("unvisited", "fresh", "stale"), default=None)
    p_list.add_argument("--station", type=int, help="Show only this station's headings")

    patrol = sub.add_parser("patrol-anchors", allow_abbrev=False,
                            help="Schedule all or pending anchor views by straight-line distance",
                            description="Drives the robot unless --dry-run is specified. The robot checks reachability "
                                        "during navigation. Retries an aborted goal once, then stops on failure.")
    scope = patrol.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="Refresh every planned view, including fresh ones")
    scope.add_argument("--pending", "--resume", action="store_true",
                       help="Only visit unvisited and stale views")
    patrol.add_argument("--dry-run", action="store_true", help="Preview visit order without navigation or path checks")
    patrol.add_argument("--return-home", action="store_true", help="Finish at the starting pose")
    patrol.add_argument("--timeout-s", type=float, help="Navigation timeout per attempt, in seconds")
    patrol.add_argument("--no-retry", dest="retry_aborted", action="store_false",
                        help="Disable the single retry 1 second after an aborted patrol or return goal")

    p_valen = sub.add_parser("valen-search", help="Predict presence and boxes together, verifying only multiple candidates")
    p_instant = sub.add_parser("instant-search", help="Search one fresh L2 RGB-D frame")
    p_instant.add_argument("--mode", choices=("accurate", "fast"), default="accurate",
                           help="Single-pass Valen presence and localization (default) or SigLIP2 matching")
    p_instant.add_argument("--threshold", type=float, help="Fast mode only, defaults to the vector-search threshold")
    p_instant.add_argument("--frame-timeout-s", type=float, default=2.0, help="Wait up to 2 s by default (max 30)")
    for p in (p_valen, p_instant):
        p.add_argument("--query", "-q", required=True, help="Target object description")
        p.add_argument("--no-export", action="store_true")

    p_vec = sub.add_parser("vector-query", help="Independent Fast-System search: query live SigLIP2 object embeddings")
    p_vec.add_argument("--query", "-q", required=True, help="Target object description")
    p_vec.add_argument("--top-k", type=int, default=None)
    p_vec.add_argument("--threshold", type=float, default=None)
    p_vec.add_argument("--use-templates", action="store_true")
    p_vec.add_argument("--include-absent", action="store_true")
    p_vec.add_argument("--include-candidates", action="store_true")
    p_vec.add_argument("--no-export", action="store_true")

    sub.add_parser("pose", help="Read live L2 robot base pose (map <- base_footprint) and speed via ROS2")

    p_nav = sub.add_parser("navigate", help="Navigate L2 robot to a planned anchor (--station/--yaw), 3D object (--object-id), or map pose (--x/--y/--yaw-deg)")
    p_nav.add_argument("--station", type=int, default=None)
    p_nav.add_argument("--yaw", type=int, default=None)
    p_nav.add_argument("--object-id", type=int, default=None)
    p_nav.add_argument("--x", type=float, default=None)
    p_nav.add_argument("--y", type=float, default=None)
    p_nav.add_argument("--yaw-deg", type=float, default=None)
    p_nav.add_argument("--timeout-s", type=float, default=None)
    p_nav.add_argument("--no-wait-snapshot", action="store_true")
    p_nav.add_argument("--dry-run", action="store_true")

    p_step = sub.add_parser("move-step", help="Execute a small active-observation step or yaw turn")
    p_step.add_argument("action", choices=["turn_left", "turn_right", "forward", "backward", "step_left", "step_right"])
    p_step.add_argument("--amount", type=float, default=None)
    p_step.add_argument("--no-capture", action="store_true")
    p_step.add_argument("--dry-run", action="store_true")

    p_wp = sub.add_parser("plan-waypoints", help="Plan route to target anchor/pose with low-detour en-route snapshot refreshes")
    p_wp.add_argument("--station", type=int, default=None)
    p_wp.add_argument("--yaw", type=int, default=None)
    p_wp.add_argument("--x", type=float, default=None)
    p_wp.add_argument("--y", type=float, default=None)
    p_wp.add_argument("--yaw-deg", type=float, default=None)
    p_wp.add_argument("--corridor-radius-m", type=float, default=0.8)
    p_wp.add_argument("--max-waypoints", type=int, default=3)
    p_wp.add_argument("--max-detour-ratio", type=float, default=0.35)

    p_vp = sub.add_parser("select-viewpoint", help="Select reachable, unoccluded observation viewpoints for a 3D object or point")
    p_vp.add_argument("--object-id", type=int, default=None)
    p_vp.add_argument("--xyz", type=float, nargs=3, default=None)
    p_vp.add_argument("--top-k", type=int, default=3)

    p_cap = sub.add_parser("capture-view", help="Capture a raw live RGB-D view with projected 3D object annotations")
    p_cap.add_argument("--no-annotate", action="store_true")
    p_cap.add_argument("--include-base64", action="store_true")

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

    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if cmd == "plan-anchors" and args.region_scan is not None:
        from .anchor_planning.region_scan import run_scan
        try:
            config = load_config(args.config, select_maps=False, use_session=False)
            result = run_scan(args.region_scan, config.l4["plan-anchors"],
                              output_dir=args.output_dir, export=not args.no_export,
                              station_spacing_m=args.station_spacing_m, yaw_step_deg=args.yaw_step_deg,
                              selection_time_limit_s=args.selection_time_limit_s)
        except (ValueError, RuntimeError, OSError, EOFError, KeyError, TypeError) as exc:
            _print_json({"status": "error", "error": str(exc), "published": False})
            return 1
        _print_json(result)
        return 0
    if cmd == "plan-anchors" and args.output_dir is not None:
        parser.error("--output-dir requires --region-scan")

    from falhv2.capabilities import OPENAI_TOOL_SCHEMAS, CapabilityRegistry, run_active_find

    if cmd == "tool-schemas":
        _print_json(OPENAI_TOOL_SCHEMAS)
        return 0

    if cmd == "valen-serve":
        from falhv2.capabilities.visual_search.cuda_server import serve_valen_cuda

        loaded = load_config(args.config)
        effective = loaded.capability_config()
        valen = effective.get("visual-search", {})
        endpoint = urlparse(str(valen.get("endpoint", "http://127.0.0.1:18765/v1/decisions")))
        return serve_valen_cuda(
            host=args.host or endpoint.hostname or "127.0.0.1",
            port=args.port or endpoint.port or 18765,
            hf_model_id=args.model_id or valen["hf_model_id"],
            hf_home=resolve_model_path(args.hf_home or valen.get("hf_home", "huggingface"),
                                       models_dir=effective.get("models_dir")),
            device=args.device or valen.get("device", "cuda"),
            batch_size=int(valen.get("batch_size", 4)),
            batch_max_tokens=int(valen.get("batch_max_tokens", 32768)),
        )

    if cmd == "save-frame":
        from .save_frame import save_frame

        try:
            result = save_frame(load_config(args.config), output_dir=args.output_dir,
                                frame_timeout_s=args.frame_timeout_s)
        except TimeoutError as exc:
            result = {"status": "frame_unavailable", "error": str(exc)}
        except (OSError, ValueError, RuntimeError) as exc:
            result = {"status": "error", "error": str(exc)}
        _print_json(result)
        return 0 if result["status"] == "ok" else 1

    toolkit = CapabilityRegistry(args.config)

    if cmd == "status":
        _print_json(toolkit.get_world_status())
    elif cmd == "live-map":
        _print_json(toolkit.get_live_map())
    elif cmd == "plan-anchors":
        _print_json(
            toolkit.plan_anchors(
                yaw_step_deg=args.yaw_step_deg,
                station_spacing_m=0.25 if args.station_spacing_m is None else args.station_spacing_m,
                dry_run=args.dry_run,
                selection_time_limit_s=args.selection_time_limit_s,
                export_artifacts=not args.no_export,
            )
        )
    elif cmd == "snap":
        from falhv2.robot_adapter.stream import capture_rgbd_pose
        from falhv2.map_maintainer.snapshot_map.manual import validate_options

        try:
            if toolkit.replaying:
                raise ValueError("snap requires a live L2 session")
            validate_options(args.radius_m, args.yaw_tol_deg, args.new, args.station)
            grid = toolkit.robot_client.get_occupancy_grid()
            frame, _, _ = capture_rgbd_pose(toolkit.system_config.l2, timeout_s=args.frame_timeout_s)
            result = toolkit.snapshots.record_manual_snapshot(
                frame, grid, radius_m=args.radius_m, yaw_tol_deg=args.yaw_tol_deg,
                new_station=args.new, station=args.station, dry_run=args.dry_run,
            )
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            _print_json({"status": "error", "error": str(exc)})
            return 1
        _print_json(result)
    elif cmd == "list-anchors":
        result = toolkit.list_anchors(status_filter=args.status)
        if args.station is not None:
            result["views"] = [v for v in result["views"] if v["station_index"] == args.station]
            result["count"] = len(result["views"])
        _print_json(result)
    elif cmd == "patrol-anchors":
        from .patrol import patrol_anchors

        result = patrol_anchors(toolkit, pending=args.pending, dry_run=args.dry_run,
                                return_home=args.return_home, timeout_s=args.timeout_s,
                                retry_aborted=args.retry_aborted)
        _print_json(result)
        return 0 if result["success"] else 1
    elif cmd in ("instant-search", "valen-search", "vector-query"):
        try:
            if cmd == "instant-search":
                result = toolkit.instant_search(
                    args.query, mode=args.mode, threshold=args.threshold,
                    frame_timeout_s=args.frame_timeout_s, export=not args.no_export,
                )
            elif cmd == "valen-search":
                result = toolkit.valen_search(args.query, export=not args.no_export)
            else:
                result = toolkit.vector_query(
                    args.query, top_k=args.top_k, threshold=args.threshold,
                    use_templates=args.use_templates, include_absent=args.include_absent,
                    include_candidates=args.include_candidates, export=not args.no_export,
                )
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            result = {"status": "error", "success": False, "error": str(exc)}
        _print_json(result)
        return 1 if "error" in result else 0
    elif cmd == "pose":
        _print_json(toolkit.get_robot_pose())
    elif cmd == "navigate":
        _print_json(
            toolkit.navigate_to(
                station_index=args.station,
                yaw_index=args.yaw,
                object_id=args.object_id,
                x=args.x,
                y=args.y,
                yaw_deg=args.yaw_deg,
                timeout_s=args.timeout_s,
                wait_for_snapshot=not args.no_wait_snapshot,
                dry_run=args.dry_run,
            )
        )
    elif cmd == "move-step":
        _print_json(
            toolkit.move_step(
                args.action,
                amount=args.amount,
                capture_after=not args.no_capture,
                dry_run=args.dry_run,
            )
        )
    elif cmd == "plan-waypoints":
        _print_json(
            toolkit.plan_waypoints(
                station_index=args.station,
                yaw_index=args.yaw,
                x=args.x,
                y=args.y,
                yaw_deg=args.yaw_deg,
                corridor_radius_m=args.corridor_radius_m,
                max_waypoints=args.max_waypoints,
                max_detour_ratio=args.max_detour_ratio,
            )
        )
    elif cmd == "select-viewpoint":
        _print_json(
            toolkit.select_viewpoint(
                object_id=args.object_id,
                target_xyz=args.xyz,
                top_k=args.top_k,
            )
        )
    elif cmd == "capture-view":
        _print_json(
            toolkit.capture_live_view(
                annotate_objects=not args.no_annotate,
                include_base64=args.include_base64,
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
