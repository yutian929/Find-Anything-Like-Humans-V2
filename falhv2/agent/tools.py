"""LLM-ready Agent Tool Layer & Python SDK for FALHv2.

All tools:
1. Have strict OpenAI Function Calling / MCP-compatible JSON schemas (`OPENAI_TOOL_SCHEMAS`).
2. Return JSON-serializable Python dicts.
3. Keep `valen_search` (post-retrieval on snapshots) and `vector_query` (Fast System SigLIP2)
   completely separate and independently callable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

from falhv2.contracts import WorldDatabase
from falhv2.ros2_bridge import Ros2Navigator, sync_live_map_to_db
from falhv2.slow_system.valen_search import HttpValenClient, build_valen_client, search_snapshots_in_db


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SLOW_CONFIG = REPO_ROOT / "configs" / "slow_system.yaml"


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
            "description": "Primary object search tool: run two-stage Valen VLM post-retrieval (whole-image inspect + crop verify) over anchor snapshots stored in world.sqlite3 and estimate 3D map coordinates.",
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
            "description": "Generate or update the anchor observation skeleton in world.sqlite3 from the current 2D occupancy grid and present 3D object AABBs using lexicographic MILP.",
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
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


class SearchAgentToolkit:
    """Unified tool implementation usable from Python, CLI, or an LLM Function-Calling loop."""

    def __init__(self, config_path: str | Path = DEFAULT_SLOW_CONFIG, *, world_db_override: str | Path | None = None):
        self.config_path = Path(config_path).expanduser().resolve()
        self.cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        db_raw = world_db_override if world_db_override is not None else self.cfg["world_db"]["path"]
        self.db_path = _resolve_repo_path(db_raw)
        self.db = WorldDatabase(self.db_path)
        self.outputs_dir = _resolve_repo_path(self.cfg.get("outputs_dir", "./outputs"))
        self.robot_profile_path = _resolve_repo_path(self.cfg["profiles"]["robot"])
        self.camera_profile_path = _resolve_repo_path(self.cfg["profiles"]["camera"])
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
        summary = self.db.get_world_summary()
        vec_endpoint = str(self.cfg.get("vector_query", {}).get("endpoint", "http://127.0.0.1:8082/v1/vector_query"))
        vec_health_url = vec_endpoint.split("/v1/")[0].rstrip("/") + "/health"
        valen_endpoint = str(self.cfg.get("valen", {}).get("endpoint", "http://127.0.0.1:18765/v1/decisions"))
        valen_health_url = valen_endpoint.split("/v1/")[0].rstrip("/") + "/health"
        summary["services"] = {
            "fast_vector_query_online": self._check_http_health(vec_health_url),
            "fast_vector_query_endpoint": vec_endpoint,
            "valen_server_online": self._check_http_health(valen_health_url),
            "valen_endpoint": valen_endpoint,
            "valen_auto_cuda_fallback": bool(self.cfg.get("valen", {}).get("auto_cuda_fallback", True)),
        }
        return summary

    def sync_ros_map(self, timeout_s: float = 5.0) -> dict[str, Any]:
        sync_live_map_to_db(self.db_path, ros_cfg=self.cfg.get("ros_nav", {}), timeout_s=timeout_s)
        return self.db.get_world_summary()

    def import_scene(self, scene_json_path: str | Path) -> dict[str, Any]:
        from falhv2.slow_system.anchor_planner import import_scene_json_to_db

        return import_scene_json_to_db(self.db_path, scene_json_path)

    def plan_anchors(
        self,
        *,
        yaw_step_deg: float | None = None,
        selection_time_limit_s: float | None = None,
        export_artifacts: bool = True,
    ) -> dict[str, Any]:
        from falhv2.slow_system.anchor_planner import plan_anchors_from_db

        robot_cfg = json.loads(self.robot_profile_path.read_text(encoding="utf-8"))
        camera_cfg = json.loads(self.camera_profile_path.read_text(encoding="utf-8"))
        return plan_anchors_from_db(
            self.db_path,
            robot_config=robot_cfg,
            camera_config=camera_cfg,
            planner_cfg=self.cfg.get("planner", {}),
            ros_cfg=self.cfg.get("ros_nav", {}),
            yaw_step_deg=yaw_step_deg,
            selection_time_limit_s=selection_time_limit_s,
            output_dir=self.outputs_dir,
            export_artifacts=export_artifacts,
        )

    def list_anchors(self, *, status_filter: str | None = None) -> dict[str, Any]:
        views = self.db.list_anchor_views(status_filter=status_filter)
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
                self._valen_client = build_valen_client(v_cfg)
            client = self._valen_client
        view_tuples = [(int(pair[0]), int(pair[1])) for pair in only_views] if only_views is not None else None
        return search_snapshots_in_db(
            self.db_path,
            query,
            client,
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
        vq_cfg = self.cfg.get("vector_query", {})
        endpoint = str(vq_cfg.get("endpoint", "http://127.0.0.1:8082/v1/vector_query"))
        payload = {
            "query": query,
            "top_k": int(vq_cfg.get("default_top_k", 5) if top_k is None else top_k),
            "threshold": float(vq_cfg.get("default_threshold", 0.10) if threshold is None else threshold),
            "use_templates": bool(use_templates),
            "include_absent": bool(include_absent),
            "include_candidates": bool(include_candidates),
        }
        req = Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        timeout = float(vq_cfg.get("timeout_s", 10.0))
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = json.load(resp)
                body["status"] = "ok"
                return body
        except HTTPError as exc:
            return {
                "status": "error",
                "endpoint": endpoint,
                "error": f"HTTP {exc.code}: {exc.read(300).decode(errors='replace')}",
            }
        except (URLError, TimeoutError) as exc:
            return {
                "status": "fast_system_offline",
                "endpoint": endpoint,
                "error": f"Fast System vector_query endpoint unreachable ({exc}); start `python -m falhv2 fast-daemon` (in conda env `falhv2`).",
            }

    def get_robot_pose(self) -> dict[str, Any]:
        nav = Ros2Navigator(self.cfg.get("ros_nav", {}))
        return nav.get_pose()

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
        nav_cfg = self.cfg.get("ros_nav", {})
        eff_timeout = float(nav_cfg.get("default_timeout_s", 90.0) if timeout_s is None else timeout_s)
        settle_s = float(nav_cfg.get("settle_s", 1.5))
        wait_snap_s = float(nav_cfg.get("wait_snapshot_timeout_s", 4.0))

        target_anchor = None
        prev_captured_ns = None
        if station_index is not None or yaw_index is not None:
            if station_index is None or yaw_index is None:
                raise ValueError("Provide both station_index and yaw_index when navigating to an anchor view")
            views = self.db.list_anchor_views()
            match = next(
                (v for v in views if (v["station_index"], v["yaw_index"]) == (int(station_index), int(yaw_index))),
                None,
            )
            if match is None:
                raise ValueError(f"Anchor view ({station_index}, {yaw_index}) not found in world.sqlite3")
            target_x, target_y, target_yaw_rad = float(match["position"][0]), float(match["position"][1]), float(match["yaw_rad"])
            target_anchor = {"station_index": int(station_index), "yaw_index": int(yaw_index)}
            prev_captured_ns = match["last_captured_ns"]
        else:
            if x is None or y is None:
                raise ValueError("Provide either (station_index, yaw_index) or explicit (x, y[, yaw_deg])")
            target_x, target_y = float(x), float(y)
            target_yaw_rad = math.radians(float(0.0 if yaw_deg is None else yaw_deg))

        nav = Ros2Navigator(nav_cfg)
        nav_res = nav.navigate_to_pose(
            target_x,
            target_y,
            target_yaw_rad,
            timeout_s=eff_timeout,
            settle_s=settle_s,
            dry_run=dry_run,
        )
        nav_res["target_anchor"] = target_anchor

        if target_anchor is not None and not dry_run and nav_res.get("status") == "succeeded" and wait_for_snapshot:
            deadline = time.monotonic() + wait_snap_s
            refreshed = False
            while time.monotonic() < deadline:
                cur_views = self.db.list_anchor_views()
                cur = next(
                    (
                        v
                        for v in cur_views
                        if (v["station_index"], v["yaw_index"]) == (target_anchor["station_index"], target_anchor["yaw_index"])
                    ),
                    None,
                )
                if cur is not None and cur["status"] == "fresh" and cur["last_captured_ns"] != prev_captured_ns:
                    refreshed = True
                    break
                time.sleep(0.2)
            nav_res["snapshot_refreshed"] = refreshed

        return nav_res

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
