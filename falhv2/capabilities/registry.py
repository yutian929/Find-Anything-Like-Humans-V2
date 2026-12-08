"""LLM-ready Agent Tool Layer & Python SDK for FALHv2.

All tools:
1. Have strict OpenAI Function Calling / MCP-compatible JSON schemas (`OPENAI_TOOL_SCHEMAS`).
2. Return JSON-serializable Python dicts.
3. Keep `valen_search` (post-retrieval on snapshots) and `vector_query` (Fast System SigLIP2)
   completely separate and independently callable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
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
            "description": "Inspect the unified SQLite world state: 2D SLAM grid, present 3D object count, anchor plan revision, snapshot counts (fresh/stale/unvisited), and service health.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "valen_search",
            "description": "Primary object search tool: run two-stage Valen VLM post-retrieval (whole-image inspect + crop verify) over anchor snapshots stored in snapshot.db and estimate 3D map coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language object description, e.g. '蓝色马克杯' or '桌上的药盒'."},
                    "predicate_min": {"type": "number", "description": "Minimum presence probability in [0, 1] (default 0.65)."},
                    "bbox_min": {"type": "number", "description": "Minimum bbox confidence in [0, 1] (default 0.50)."},
                    "only_views": {
                        "type": "array",
                        "description": "Optional subset of [station_index, yaw_index] pairs for incremental checking after visiting an anchor.",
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
            "name": "vector_query",
            "description": "Independent Fast-System vector retrieval tool: query live 3D object instances via SigLIP2 / TextRegion cosine similarity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Object text query for SigLIP2 cosine ranking."},
                    "top_k": {"type": "integer", "description": "Maximum number of ranked 3D instances to return (default 5)."},
                    "threshold": {"type": "number", "description": "Raw cosine similarity threshold (default 0.10)."},
                    "use_templates": {"type": "boolean", "description": "Whether to ensemble prompt templates (default false)."},
                    "include_absent": {"type": "boolean", "description": "Include instances currently marked absent (default false)."},
                    "include_candidates": {"type": "boolean", "description": "Also return unpromoted candidate instances (default false)."},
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
            "description": "Generate or update the anchor observation skeleton in snapshot.db from the current 2D occupancy grid and present 3D object AABBs using lexicographic MILP.",
            "parameters": {
                "type": "object",
                "properties": {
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
            "name": "navigate_to",
            "description": "Navigate the RealMan L2 robot via ROS2 Nav2 (/rm_app/rm_slam_nav) either to a planned anchor view (station_index, yaw_index) or to explicit map coordinates (x, y, yaw_deg).",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_index": {"type": "integer", "description": "Planned anchor station index."},
                    "yaw_index": {"type": "integer", "description": "Planned anchor yaw index at that station."},
                    "x": {"type": "number", "description": "Explicit target X in map frame (meters)."},
                    "y": {"type": "number", "description": "Explicit target Y in map frame (meters)."},
                    "yaw_deg": {"type": "number", "description": "Explicit target yaw in map frame (degrees)."},
                    "timeout_s": {"type": "number", "description": "Navigation timeout in seconds (default 90)."},
                    "wait_for_snapshot": {
                        "type": "boolean",
                        "description": "When navigating to (station_index, yaw_index), wait briefly after arrival for Fast System to record a fresh snapshot (default true).",
                    },
                    "dry_run": {"type": "boolean", "description": "Check Nav2 readiness and current pose without moving the robot (default false)."},
                },
                "additionalProperties": False,
            },
        },
    },
]


def _resolve_repo_path(raw: str | Path) -> Path:
    return resolve_path(raw)


class CapabilityRegistry:
    """Unified tool implementation usable from Python, CLI, or an LLM Function-Calling loop."""

    def __init__(self, config_path: str | Path | None = None, *, world_db_override: str | Path | None = None):
        self.config_path = Path(config_path or default_config_path()).expanduser().resolve()
        self.system_config = load_config(self.config_path)
        self.cfg = self.system_config.capability_config()
        maps = self.cfg.get("maps") or {}
        db_raw = world_db_override if world_db_override is not None else (
            maps["object_db"] if maps.get("object_db") else self.cfg["world_db"]["path"])
        self.db_path = _resolve_repo_path(db_raw)
        self.snapshot_db_path = _resolve_repo_path(maps["snapshot_db"]) if maps.get("snapshot_db") else None
        self.snapshots_dir = _resolve_repo_path(maps["snapshots_dir"]) if maps.get("snapshots_dir") else None
        self.objects = ObjectMapStore(self.db_path)
        self.snapshots = SnapshotMapStore(
            self.objects, self.snapshot_db_path or self.db_path.parent / "snapshot.db",
            self.snapshots_dir,
        )
        self.outputs_dir = _resolve_repo_path(self.cfg.get("outputs_dir", "./outputs"))
        self.robot_profile_path = _resolve_repo_path(self.cfg["profiles"]["robot"]) if self.cfg.get("profiles") else None
        self.camera_profile_path = _resolve_repo_path(self.cfg["profiles"]["camera"]) if self.cfg.get("profiles") else None
        self.robot_client = RobotAdapterClient(self.cfg.get("robot_adapter", {}).get("rpc_endpoint", DEFAULT_RPC_ENDPOINT)) if maps else None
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
        vec_endpoint = str(self.cfg.get("vector_query", {}).get("endpoint", "http://127.0.0.1:18761/v1/vector_query"))
        vec_health_url = vec_endpoint.split("/v1/")[0].rstrip("/") + "/health"
        valen_endpoint = str(self.cfg.get("valen", {}).get("endpoint", "http://127.0.0.1:18765/v1/decisions"))
        valen_health_url = valen_endpoint.split("/v1/")[0].rstrip("/") + "/health"
        summary["services"] = {
            "robot_adapter_online": self._robot_adapter_online(),
            "fast_vector_query_online": self._check_http_health(vec_health_url),
            "fast_vector_query_endpoint": vec_endpoint,
            "valen_server_online": self._check_http_health(valen_health_url),
            "valen_endpoint": valen_endpoint,
            "valen_auto_cuda_fallback": bool(self.cfg.get("valen", {}).get("auto_cuda_fallback", True)),
        }
        return summary

    def _robot_adapter_online(self) -> bool:
        if self.robot_client is None:
            return False
        try:
            return self.robot_client.health(timeout_s=0.8).get("protocol_version") == PROTOCOL_VERSION
        except Exception:
            return False

    def reset_maps(self, *, reset_snapshots: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"object_map": self.objects.reset_objects()}
        self.snapshots.mark_all_stale("object_map_reset")
        if reset_snapshots:
            result["snapshot_map"] = self.snapshots.reset_snapshots()
        return result

    def sync_ros_map(self, timeout_s: float = 5.0) -> dict[str, Any]:
        if self.robot_client is None:
            raise RuntimeError("Robot adapter client is not configured; start L2 with `bash robot.sh <robot>`")
        from falhv2.robot_adapter.models import GridData
        self.objects.upsert_grid(GridData(**self.robot_client.get_occupancy_grid()))
        self.objects.update_camera_calibration(self.robot_client.get_camera_calibration())
        return self.snapshots.get_world_summary()

    def import_scene(self, scene_json_path: str | Path) -> dict[str, Any]:
        from falhv2.capabilities.anchor_planning import import_scene_json_to_db

        return import_scene_json_to_db(self.db_path, scene_json_path,
                                       snapshot_db_path=self.snapshot_db_path, snapshots_dir=self.snapshots_dir)

    def plan_anchors(
        self,
        *,
        yaw_step_deg: float | None = None,
        selection_time_limit_s: float | None = None,
        export_artifacts: bool = True,
    ) -> dict[str, Any]:
        from falhv2.capabilities.anchor_planning import plan_anchors_from_db

        robot_cfg = self.robot_client.get_robot_spec() if self.robot_client else json.loads(self.robot_profile_path.read_text(encoding="utf-8"))
        camera_cfg = self.robot_client.get_camera_calibration() if self.robot_client else json.loads(self.camera_profile_path.read_text(encoding="utf-8"))
        return plan_anchors_from_db(
            self.db_path,
            snapshot_db_path=self.snapshot_db_path,
            snapshots_dir=self.snapshots_dir,
            robot_config=robot_cfg,
            camera_config=camera_cfg,
            planner_cfg=self.cfg.get("planner", {}),
            robot_client=self.robot_client,
            ros_cfg=self.cfg.get("ros_nav", {}),
            yaw_step_deg=yaw_step_deg,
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

    def valen_search(
        self,
        query: str,
        *,
        predicate_min: float | None = None,
        bbox_min: float | None = None,
        only_views: list[list[int]] | list[tuple[int, int]] | None = None,
        valen_client_override: Any = None,
    ) -> dict[str, Any]:
        v_cfg = self.cfg.get("valen", {})
        p_min = float(v_cfg.get("predicate_min", 0.65)) if predicate_min is None else float(predicate_min)
        b_min = float(v_cfg.get("bbox_min", 0.50)) if bbox_min is None else float(bbox_min)
        client = valen_client_override
        if client is None:
            if self._valen_client is None or isinstance(self._valen_client, HttpValenClient):
                self._valen_client = build_valen_client(v_cfg, models_dir=self.cfg.get("models_dir"))
            client = self._valen_client
        view_tuples = [(int(pair[0]), int(pair[1])) for pair in only_views] if only_views is not None else None
        return search_snapshots_in_db(
            self.db_path,
            query,
            client,
            snapshot_db_path=self.snapshot_db_path,
            snapshots_dir=self.snapshots_dir,
            predicate_min=p_min,
            bbox_min=b_min,
            only_views=view_tuples,
            output_root=self.outputs_dir,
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
    ) -> dict[str, Any]:
        from .vector_search import query_vectors
        return query_vectors(self.cfg.get("vector_query", {}), query, top_k=top_k,
            threshold=threshold, use_templates=use_templates,
            include_absent=include_absent, include_candidates=include_candidates)

    def get_robot_pose(self) -> dict[str, Any]:
        from .navigation import get_robot_pose
        return get_robot_pose(self.robot_client, self.cfg.get("navigation") or self.cfg.get("ros_nav", {}))

    def navigate_to(
        self,
        *,
        station_index: int | None = None,
        yaw_index: int | None = None,
        x: float | None = None,
        y: float | None = None,
        yaw_deg: float | None = None,
        timeout_s: float | None = None,
        wait_for_snapshot: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        from .navigation import navigate_to
        return navigate_to(self.snapshots, self.robot_client,
            self.cfg.get("navigation") or self.cfg.get("ros_nav", {}),
            station_index=station_index, yaw_index=yaw_index, x=x, y=y,
            yaw_deg=yaw_deg, timeout_s=timeout_s,
            wait_for_snapshot=wait_for_snapshot, dry_run=dry_run)

    def dispatch_tool(self, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        """Execute any registered tool by name (accepts JSON string or dict arguments)."""
        if isinstance(arguments, str):
            args = json.loads(arguments) if arguments.strip() else {}
        else:
            args = dict(arguments or {})

        table = {
            "get_world_status": self.get_world_status,
            "valen_search": self.valen_search,
            "vector_query": self.vector_query,
            "plan_anchors": self.plan_anchors,
            "list_anchors": self.list_anchors,
            "navigate_to": self.navigate_to,
        }
        if name not in table:
            raise ValueError(f"Unknown tool {name!r}; available: {sorted(table)}")
        return table[name](**args)


SearchAgentToolkit = CapabilityRegistry
