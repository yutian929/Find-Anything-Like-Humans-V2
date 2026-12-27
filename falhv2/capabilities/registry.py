"""LLM-ready Agent Tool Layer & Python SDK for FALHv2.

All tools:
1. Have strict OpenAI Function Calling / MCP-compatible JSON schemas (`OPENAI_TOOL_SCHEMAS`).
2. Return JSON-serializable Python dicts.
3. Keep snapshot, vector, live-frame, raw-vision, routing, and step-control skills independently callable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence
from urllib.request import urlopen

from falhv2.config import default_config_path, load_config
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.robot_adapter.client import RobotAdapterClient
from falhv2.robot_adapter.base import DEFAULT_RPC_ENDPOINT, PROTOCOL_VERSION
from falhv2.capabilities.visual_search import HttpValenClient, build_valen_client, search_snapshots_in_db
from falhv2.paths import resolve_path


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_world_status",
            "description": "Inspect the current L2 SLAM grid, object-map box count, snapshot-plan revision, snapshot counts, and service health.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_robot_pose",
            "description": "Read the robot's current 2D pose (x, y, yaw_rad, yaw_deg) in the SLAM map frame.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "valen_search",
            "description": "Predict presence and boxes jointly for each snapshot. Accept one valid candidate directly or verify all candidates if several qualify. Return ranked views and 3D map coordinate estimates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language object description, e.g. '瓶装牛奶' or '蓝色马克杯'."},
                    "only_views": {
                        "type": "array",
                        "description": "Optional subset of [station_index, yaw_index] pairs for incremental checking after refreshing an anchor.",
                        "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "instant_search",
            "description": "Predict presence and a target box together on one live L2 RGB-D frame. A hit requires presence probability of at least 0.5 and a valid box. Return map coordinates when available and optionally diagnose an empty or occluded expected_xyz region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "frame_timeout_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 30},
                    "export": {"type": "boolean"},
                    "expected_xyz": {
                        "type": "array",
                        "description": "Optional expected [x, y, z] map coordinate to classify misses as empty vs occluded.",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vector_query",
            "description": "Query live 3D object instances in the fast 3D map using multi-view SigLIP2 vector search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Object description for vector search."},
                    "top_k": {"type": "integer", "description": "Optional maximum number of matches above the threshold. By default all matches are returned."},
                    "threshold": {"type": "number", "description": "Minimum retrieval score, exclusive (default 0.10)."},
                    "use_templates": {"type": "boolean", "description": "Whether to ensemble prompt templates (default false)."},
                    "include_absent": {"type": "boolean", "description": "Include instances currently marked absent (default false)."},
                    "include_candidates": {"type": "boolean", "description": "Reserved candidate flag. Must be false."},
                    "export": {"type": "boolean", "description": "Write a report and annotated evidence when available (default true)."},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_anchors",
            "description": "Generate or update the global anchor observation plan in snapshot.db from the current 2D occupancy grid and 3D object AABBs using lexicographic MILP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dry_run": {"type": "boolean", "description": "Preview only, never publish or replace snapshots."},
                    "station_spacing_m": {"type": "number", "description": "Coarse spacing in metres (0 for native resolution)."},
                    "yaw_step_deg": {"type": "number", "description": "Yaw discretization step in degrees (default 30.0)."},
                    "selection_time_limit_s": {"type": "number", "description": "Optional MILP solver budget in seconds."},
                    "export_artifacts": {"type": "boolean", "description": "Export HTML/JSON/SVG visualizations to outputs/ (default true)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_anchors",
            "description": "List planned anchor views (station_index, yaw_index), their 2D map poses, expected 3D objects, and snapshot status ('unvisited', 'fresh', or 'stale').",
            "parameters": {
                "type": "object",
                "properties": {
                    "status_filter": {
                        "type": "string",
                        "enum": ["unvisited", "fresh", "stale"],
                        "description": "Optional filter by snapshot freshness state.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_waypoints",
            "description": "Plan a route to a target anchor or map pose while inserting low-detour en-route unvisited/stale anchor stops along the corridor to opportunistically refresh snapshots.",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_index": {"type": "integer", "description": "Primary target anchor station index."},
                    "yaw_index": {"type": "integer", "description": "Primary target anchor yaw index."},
                    "x": {"type": "number", "description": "Explicit primary target X in map frame (meters)."},
                    "y": {"type": "number", "description": "Explicit primary target Y in map frame (meters)."},
                    "yaw_deg": {"type": "number", "description": "Explicit primary target yaw in map frame (degrees)."},
                    "corridor_radius_m": {"type": "number", "description": "Max corridor distance from primary path for en-route anchors (default 0.8 m)."},
                    "max_waypoints": {"type": "integer", "description": "Max en-route refresh stops to insert before target (default 3)."},
                    "max_detour_ratio": {"type": "number", "description": "Max extra path length ratio allowed (default 0.35)."},
                    "include_fresh_older_than_s": {"type": "number", "description": "Optionally also refresh 'fresh' anchors older than this age in seconds."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_viewpoint",
            "description": "Compute reachable, unoccluded observation poses for a specific 3D object_id or target_xyz using current 3D boxes and grid clearance without overwriting the global anchor plan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "integer", "description": "Numeric 3D object ID in object.db."},
                    "target_xyz": {
                        "type": "array",
                        "description": "Explicit [x, y, z] 3D target coordinate in map frame.",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                    "box_size_m": {"type": "number", "description": "Assumed target box size in meters when using target_xyz (default 0.25)."},
                    "top_k": {"type": "integer", "description": "Number of ranked viewpoints to return (default 3)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate_to",
            "description": "Navigate the robot either to a planned anchor (station_index, yaw_index), to an unoccluded observation pose for object_id, or to explicit map coordinates (x, y, yaw_deg).",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_index": {"type": "integer", "description": "Planned anchor station index."},
                    "yaw_index": {"type": "integer", "description": "Planned anchor yaw index at that station."},
                    "object_id": {"type": "integer", "description": "3D object ID in object.db (auto-selects a reachable observation viewpoint)."},
                    "x": {"type": "number", "description": "Explicit target X in map frame (meters)."},
                    "y": {"type": "number", "description": "Explicit target Y in map frame (meters)."},
                    "yaw_deg": {"type": "number", "description": "Explicit target yaw in map frame (degrees)."},
                    "timeout_s": {"type": "number", "description": "Navigation timeout in seconds (default 90)."},
                    "wait_for_snapshot": {
                        "type": "boolean",
                        "description": "When navigating to (station_index, yaw_index), wait briefly after arrival for L3 to record a fresh snapshot (default true).",
                    },
                    "dry_run": {"type": "boolean", "description": "Check readiness without moving the robot (default false)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_step",
            "description": "Execute a small, collision-checked local step or yaw rotation for active observation near a candidate region, optionally capturing a fresh view afterward.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["turn_left", "turn_right", "forward", "backward", "step_left", "step_right"],
                        "description": "Local active observation adjustment direction.",
                    },
                    "amount": {
                        "type": "number",
                        "description": "Degrees for turn_left/turn_right (default 25, max 180) or meters for linear steps (default 0.30, max 0.80).",
                    },
                    "capture_after": {
                        "type": "boolean",
                        "description": "Capture a fresh live view immediately after completing the step (default true).",
                    },
                    "include_base64": {
                        "type": "boolean",
                        "description": "Include base64 JPEG data URL in captured view for direct VLM inspection (default false).",
                    },
                    "dry_run": {"type": "boolean", "description": "Check clearance without moving (default false)."},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "capture_live_view",
            "description": "Capture the latest raw L2 RGB-D frame directly (without Valen filtering) with projected 3D object annotations so a multimodal VLM can inspect the live view.",
            "parameters": {
                "type": "object",
                "properties": {
                    "annotate_objects": {"type": "boolean", "description": "Overlay visible 3D object IDs (#id) on the image (default true)."},
                    "include_base64": {"type": "boolean", "description": "Return a JPEG data URL in image_base64 for VLM vision input (default false)."},
                    "max_image_dim": {"type": "integer", "description": "Max side length for base64 encoding (default 960)."},
                    "frame_timeout_s": {"type": "number", "description": "Timeout waiting for a fresh L2 frame (default 2.0 s)."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_snapshot_view",
            "description": "Read a stored anchor snapshot RGB image directly from snapshot.db (even if Valen missed the target) for VLM visual inspection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_index": {"type": "integer"},
                    "yaw_index": {"type": "integer"},
                    "slot": {"type": "string", "enum": ["latest", "last", "first"], "description": "Snapshot slot to read (default 'latest')."},
                    "include_base64": {"type": "boolean", "description": "Return a JPEG data URL in image_base64 (default false)."},
                    "max_image_dim": {"type": "integer", "description": "Max side length for base64 encoding (default 960)."},
                },
                "required": ["station_index", "yaw_index"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "localize_box_3d",
            "description": "Project a VLM-detected 2D bounding box (bbox_norm in [0,1] or [0,1000], or bbox_xyxy_px) or visible object_id from a live/snapshot frame_ref into 3D map coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "frame_ref": {"type": "string", "description": "Frame handle returned by capture_live_view or read_snapshot_view (e.g. 'live:123' or 'snapshot:0:1:last')."},
                    "bbox_norm": {
                        "type": "array",
                        "description": "Normalized 2D box [x0, y0, x1, y1] in [0, 1] or [0, 1000].",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "bbox_xyxy_px": {
                        "type": "array",
                        "description": "Pixel 2D box [x0, y0, x1, y1].",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "object_id": {"type": "integer", "description": "Visible 3D object ID (#id) from visible_objects."},
                },
                "required": ["frame_ref"],
                "additionalProperties": False,
            },
        },
    },
]


def _resolve_repo_path(raw: str | Path) -> Path:
    return resolve_path(raw)


class CapabilityRegistry:
    """Unified tool implementation usable from Python, CLI, or an LLM Function-Calling loop."""

    def __init__(self, config_path: str | Path | None = None):
        self.config_path = Path(config_path or default_config_path()).expanduser().resolve()
        self.system_config = load_config(self.config_path)
        self.cfg = self.system_config.capability_config()
        maps = self.cfg.get("maps") or {}
        self.db_path = _resolve_repo_path(maps["object_db"])
        self.snapshot_db_path = _resolve_repo_path(maps["snapshot_db"]) if maps.get("snapshot_db") else None
        self.snapshots_dir = _resolve_repo_path(maps["snapshots_dir"]) if maps.get("snapshots_dir") else None
        self.objects = ObjectMapStore(self.db_path)
        self.snapshots = SnapshotMapStore(
            self.objects,
            self.snapshot_db_path or self.db_path.parent / "snapshot.db",
            self.snapshots_dir,
        )
        self.outputs_dir = _resolve_repo_path(self.cfg.get("outputs_dir", "./outputs"))
        session = self.system_config.session or {}
        self.replaying = session.get("source") == "replay"
        if self.replaying:
            from falhv2.map_maintainer.replay import RecordedRobot

            self.robot_client = RecordedRobot(session["state_path"])
        else:
            self.robot_client = RobotAdapterClient(
                self.cfg.get("robot_adapter", {}).get("rpc_endpoint", DEFAULT_RPC_ENDPOINT)
            )
        self._valen_client = None

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return OPENAI_TOOL_SCHEMAS

    def _check_http_health(self, url: str, timeout: float = 0.8) -> bool:
        try:
            with urlopen(url, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def get_world_status(self) -> dict[str, Any]:
        summary = self.snapshots.get_world_summary()
        try:
            live_grid = self.robot_client.get_occupancy_grid() if self.robot_client else None
        except Exception:
            live_grid = None
        summary["has_grid"] = live_grid is not None
        summary["grid"] = (
            {key: live_grid[key] for key in ("width", "height", "resolution", "origin")}
            if live_grid
            else None
        )
        summary["grid_revision"] = live_grid["revision"] if live_grid else 0
        if live_grid:
            summary["map_id"] = live_grid["map_id"]
        vec_endpoint = str(
            self.cfg.get("vector-search", {}).get("endpoint", "http://127.0.0.1:18761/v1/vector_query")
        )
        vec_health_url = vec_endpoint.split("/v1/")[0].rstrip("/") + "/health"
        valen_endpoint = str(
            self.cfg.get("visual-search", {}).get("endpoint", "http://127.0.0.1:18765/v1/decisions")
        )
        valen_health_url = valen_endpoint.split("/v1/")[0].rstrip("/") + "/health"
        summary["services"] = {
            "robot_adapter_online": self._robot_adapter_online(),
            "fast_vector_query_online": self._check_http_health(vec_health_url),
            "fast_vector_query_endpoint": vec_endpoint,
            "valen_server_online": self._check_http_health(valen_health_url),
            "valen_endpoint": valen_endpoint,
            "valen_auto_cuda_fallback": bool(self.cfg.get("visual-search", {}).get("auto_cuda_fallback", True)),
            "dashboard_online": self._check_http_health("http://127.0.0.1:18766/api/health"),
        }
        if self.replaying:
            summary["replay"] = self.robot_client.status()
        return summary

    def _robot_adapter_online(self) -> bool:
        if self.replaying or self.robot_client is None:
            return False
        try:
            return self.robot_client.health(timeout_s=0.8).get("protocol_version") == PROTOCOL_VERSION
        except Exception:
            return False

    def reset_maps(self, *, reset_snapshots: bool = False) -> dict[str, Any]:
        from fcntl import LOCK_EX, LOCK_NB, flock
        from falhv2.map_maintainer.object_map.instance_mapping.config import load_config as load_object_map_config
        from falhv2.map_maintainer.storage.fast_writer import remove_instance_checkpoint

        checkpoint = load_object_map_config(
            self.system_config.l3["object_map"], models_dir=self.system_config.runtime["models_dir"]
        ).map_database.path
        lock_path = self.objects.path.with_name(self.objects.path.name + ".writer.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Stop the L3 map daemon before resetting the object map") from exc
            remove_instance_checkpoint(checkpoint)
            result: dict[str, Any] = {"object_map": self.objects.reset_boxes()}
            self.snapshots.mark_all_stale("object_map_reset")
            if reset_snapshots:
                result["snapshot_map"] = self.snapshots.reset_snapshots()
            return result

    def get_live_map(self) -> dict[str, Any]:
        """Read the current L2 grid and camera without writing object.db."""
        return {
            "grid": self.robot_client.get_occupancy_grid(),
            "camera_config": self.robot_client.get_camera_calibration(),
        }

    def plan_anchors(
        self,
        *,
        yaw_step_deg: float | None = None,
        station_spacing_m: float = 0.25,
        dry_run: bool = False,
        selection_time_limit_s: float | None = None,
        export_artifacts: bool = True,
    ) -> dict[str, Any]:
        from falhv2.capabilities.anchor_planning import plan_anchors_from_live

        robot_cfg = self.robot_client.get_robot_spec()
        camera_cfg = self.robot_client.get_camera_calibration()
        return plan_anchors_from_live(
            self.db_path,
            snapshot_db_path=self.snapshot_db_path,
            snapshots_dir=self.snapshots_dir,
            robot_config=robot_cfg,
            camera_config=camera_cfg,
            planner_cfg=self.cfg.get("plan-anchors", {}),
            robot_client=self.robot_client,
            yaw_step_deg=yaw_step_deg,
            station_spacing_m=station_spacing_m,
            dry_run=dry_run,
            selection_time_limit_s=selection_time_limit_s,
            output_dir=self.outputs_dir,
            export_artifacts=export_artifacts,
        )

    def list_anchors(self, *, status_filter: str | None = None) -> dict[str, Any]:
        views = self.snapshots.list_anchor_views(status_filter=status_filter)
        return {
            "status_filter": status_filter,
            "count": len(views),
            "views": views,
        }

    def _get_valen_client(self, query, override):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if override is not None:
            return override
        if self._valen_client is None or isinstance(self._valen_client, HttpValenClient):
            self._valen_client = build_valen_client(self.cfg["visual-search"], models_dir=self.cfg.get("models_dir"))
        return self._valen_client

    def instant_search(
        self,
        query: str,
        *,
        mode: str = "accurate",
        threshold: float | None = None,
        frame_timeout_s: float = 2.0,
        export: bool = True,
        expected_xyz: Sequence[float] | None = None,
        valen_client_override: Any = None,
    ) -> dict[str, Any]:
        from falhv2.robot_adapter.stream import latest_rgbd_pose
        from .instant_search import search_frame, search_frame_fast

        if mode not in ("fast", "accurate"):
            raise ValueError("mode must be fast or accurate")
        if threshold is not None and mode != "fast":
            raise ValueError("instant-search threshold is only supported in fast mode")
        if mode == "fast":
            vector = self.cfg["vector-search"]
            if threshold is None:
                threshold = vector["default_threshold"]
            if type(threshold) not in (int, float) or not -1 <= threshold <= 1:
                raise ValueError("threshold must be a number in [-1, 1]")
        if self.replaying:
            return {"status": "replay_unavailable", "success": False,
                    "error": "instant-search requires a live L2 session"}
        if mode == "accurate":
            client = self._get_valen_client(query, valen_client_override)
        try:
            frame = latest_rgbd_pose(self.system_config.l2, timeout_s=frame_timeout_s)
        except TimeoutError as exc:
            return {"status": "frame_unavailable", "success": False, "error": str(exc)}
        output_root = self.outputs_dir if export else None
        if mode == "fast":
            return search_frame_fast(frame, query.strip(), vector, threshold=threshold,
                                     output_root=output_root, expected_xyz=expected_xyz)
        return search_frame(frame, query.strip(), client, output_root=output_root, expected_xyz=expected_xyz)

    def valen_search(
        self,
        query: str,
        *,
        only_views: list[list[int]] | list[tuple[int, int]] | None = None,
        valen_client_override: Any = None,
        export: bool = True,
    ) -> dict[str, Any]:
        client = self._get_valen_client(query, valen_client_override)
        view_tuples = [(int(pair[0]), int(pair[1])) for pair in only_views] if only_views is not None else None
        return search_snapshots_in_db(
            self.db_path,
            query,
            client,
            snapshot_db_path=self.snapshot_db_path,
            snapshots_dir=self.snapshots_dir,
            only_views=view_tuples,
            batch_size=int(self.cfg["visual-search"]["batch_size"]),
            output_root=self.outputs_dir if export else None,
        )

    def vector_query(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        use_templates: bool = False,
        include_absent: bool = False,
        include_candidates: bool = False,
        export: bool = True,
    ) -> dict[str, Any]:
        from .vector_search import query_vectors

        return query_vectors(
            self.cfg.get("vector-search", {}),
            query,
            top_k=top_k,
            threshold=threshold,
            use_templates=use_templates,
            include_absent=include_absent,
            include_candidates=include_candidates,
            export=export,
        )

    def get_robot_pose(self) -> dict[str, Any]:
        from .navigation import get_robot_pose

        return get_robot_pose(self.robot_client, self.cfg.get("navigate", {}))

    def plan_waypoints(
        self,
        *,
        station_index: int | None = None,
        yaw_index: int | None = None,
        x: float | None = None,
        y: float | None = None,
        yaw_deg: float | None = None,
        corridor_radius_m: float = 0.8,
        max_waypoints: int = 3,
        max_detour_ratio: float = 0.35,
        include_fresh_older_than_s: float | None = None,
    ) -> dict[str, Any]:
        from .navigation import plan_waypoints

        return plan_waypoints(
            self.snapshots,
            self.robot_client,
            self.cfg.get("navigate", {}),
            station_index=station_index,
            yaw_index=yaw_index,
            x=x,
            y=y,
            yaw_deg=yaw_deg,
            corridor_radius_m=corridor_radius_m,
            max_waypoints=max_waypoints,
            max_detour_ratio=max_detour_ratio,
            include_fresh_older_than_s=include_fresh_older_than_s,
        )

    def select_viewpoint(
        self,
        *,
        object_id: int | None = None,
        target_xyz: Sequence[float] | None = None,
        box_size_m: float = 0.25,
        top_k: int = 3,
    ) -> dict[str, Any]:
        from .navigation import select_viewpoint

        return select_viewpoint(
            self.objects,
            self.snapshots,
            self.robot_client,
            self.system_config,
            object_id=object_id,
            target_xyz=target_xyz,
            box_size_m=box_size_m,
            top_k=top_k,
        )

    def navigate_to(
        self,
        *,
        station_index: int | None = None,
        yaw_index: int | None = None,
        object_id: int | None = None,
        x: float | None = None,
        y: float | None = None,
        yaw_deg: float | None = None,
        timeout_s: float | None = None,
        wait_for_snapshot: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        from .navigation import navigate_to

        return navigate_to(
            self.snapshots,
            self.robot_client,
            self.cfg.get("navigate", {}),
            station_index=station_index,
            yaw_index=yaw_index,
            object_id=object_id,
            objects_store=self.objects,
            system_config=self.system_config,
            x=x,
            y=y,
            yaw_deg=yaw_deg,
            timeout_s=timeout_s,
            wait_for_snapshot=wait_for_snapshot,
            dry_run=dry_run,
        )

    def approach(
        self,
        xyz: Sequence[float],
        *,
        stand_off_m: float,
        tolerance_m: float = 0.125,
        increment_m: float = 0.20,
        min_move_m: float = 0.08,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        from .navigation.approach import plan_approach

        plan = plan_approach(
            self.robot_client, xyz, stand_off_m=stand_off_m,
            tolerance_m=tolerance_m, increment_m=increment_m, min_move_m=min_move_m,
        )
        if plan["status"] != "planned":
            return plan
        return self.navigate_to(**plan["target"], wait_for_snapshot=False, dry_run=dry_run)

    def move_step(
        self,
        action: str,
        *,
        amount: float | None = None,
        timeout_s: float | None = None,
        capture_after: bool = True,
        include_base64: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        from .navigation import move_step

        res = move_step(
            self.robot_client,
            self.cfg.get("navigate", {}),
            action=action,
            amount=amount,
            timeout_s=timeout_s,
            dry_run=dry_run,
        )
        if capture_after and not dry_run and res.get("status") == "succeeded":
            obs = self.capture_live_view(include_base64=include_base64)
            if obs.get("status") == "ok":
                res["observation"] = obs
        return res

    def capture_live_view(
        self,
        *,
        annotate_objects: bool = True,
        include_base64: bool = False,
        max_image_dim: int = 960,
        frame_timeout_s: float = 2.0,
    ) -> dict[str, Any]:
        from .raw_vision import capture_live_view

        return capture_live_view(
            self,
            annotate_objects=annotate_objects,
            include_base64=include_base64,
            max_image_dim=max_image_dim,
            frame_timeout_s=frame_timeout_s,
        )

    def read_snapshot_view(
        self,
        station_index: int,
        yaw_index: int,
        *,
        slot: str = "latest",
        include_base64: bool = False,
        max_image_dim: int = 960,
    ) -> dict[str, Any]:
        from .raw_vision import read_snapshot_view

        return read_snapshot_view(
            self,
            station_index=station_index,
            yaw_index=yaw_index,
            slot=slot,
            include_base64=include_base64,
            max_image_dim=max_image_dim,
        )

    def localize_box_3d(
        self,
        frame_ref: str,
        *,
        bbox_norm: Sequence[float] | None = None,
        bbox_xyxy_px: Sequence[int] | None = None,
        object_id: int | None = None,
    ) -> dict[str, Any]:
        from .raw_vision import localize_box_3d

        return localize_box_3d(
            self,
            frame_ref=frame_ref,
            bbox_norm=bbox_norm,
            bbox_xyxy_px=bbox_xyxy_px,
            object_id=object_id,
        )

    def dispatch_tool(self, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        """Execute any registered tool by name (accepts JSON string or dict arguments)."""
        if isinstance(arguments, str):
            args = json.loads(arguments) if arguments.strip() else {}
        else:
            args = dict(arguments or {})

        table = {
            "get_world_status": self.get_world_status,
            "get_robot_pose": self.get_robot_pose,
            "valen_search": self.valen_search,
            "instant_search": self.instant_search,
            "vector_query": self.vector_query,
            "plan_anchors": self.plan_anchors,
            "list_anchors": self.list_anchors,
            "plan_waypoints": self.plan_waypoints,
            "select_viewpoint": self.select_viewpoint,
            "navigate_to": self.navigate_to,
            "move_step": self.move_step,
            "capture_live_view": self.capture_live_view,
            "read_snapshot_view": self.read_snapshot_view,
            "localize_box_3d": self.localize_box_3d,
        }
        if name not in table:
            raise ValueError(f"Unknown tool {name!r}; available: {sorted(table)}")
        return table[name](**args)


SearchAgentToolkit = CapabilityRegistry
