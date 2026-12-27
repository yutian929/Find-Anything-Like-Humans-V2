"""Load and validate the root, layer, and robot configuration files once."""

from __future__ import annotations

from dataclasses import dataclass
from ipaddress import IPv4Address
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

import yaml

from falhv2.paths import config_path


LAYER_NAMES = ("L2", "L3", "L4", "L5")
HTTP_DEFAULTS = {"enabled": True, "host": "127.0.0.1", "port": 18767}
DASHBOARD_DEFAULTS = {
    "enabled": True,
    "map_refresh_s": 10.0,
    "cloud_refresh_s": 30.0,
    "pose_refresh_s": 2.0,
}
L2_KEYS = frozenset({
    "rpc_endpoint", "stream_endpoint", "sync_slop_ms", "odom_slop_ms",
    "max_frame_age_ms", "max_future_ms", "tf_timeout_ms",
    "max_telemetry_age_s", "max_grid_age_s",
})
L2_TIMING_KEYS = (
    "sync_slop_ms", "odom_slop_ms", "max_frame_age_ms",
    "max_future_ms", "tf_timeout_ms",
)
LAYER_KEYS = {
    "L2": L2_KEYS,
    "L3": frozenset({"maps", "map_maintainer", "snapshot_maintainer", "object_map"}),
    "L4": frozenset({"plan-anchors", "visual-search", "vector-search", "navigate"}),
    "L5": frozenset({"enabled", "http", "agent"}),
}
L3_SUBKEYS = {
    "maps": frozenset({"object_db", "snapshot_db", "snapshots_dir"}),
    "map_maintainer": frozenset({"reset_dual_map_on_start", "object_algorithm_factory"}),
    "snapshot_maintainer": frozenset({"xy_tol_m", "yaw_tol_deg"}),
}
ANCHOR_OBSERVATION_KEYS = (
    "min_distance_m", "max_distance_m", "min_in_frame_fraction",
    "min_visible_pixels", "min_observation_score",
)
REGION_KEYS = frozenset({
    "station_spacing_m", "yaw_step_deg", "start_component_only", "max_link_gap_m",
    "max_xy_span_m", "max_z_span_m", "frame_margin", "reference_size_m", "min_reference_px",
    "min_visible_fraction", "min_visible_pixels", "member_pixels", "sample_width", "audit_width",
    "min_visible_member_fraction", "score_weights", "detail_saturation",
})
L4_SUBKEYS = {
    "plan-anchors": frozenset({
        *ANCHOR_OBSERVATION_KEYS,
        "yaw_step_deg", "observation_workers", "observation_executor",
        "selection_time_limit_s", "audit_sample_grid", "max_audit_retries",
        "same_cost_repair_time_limit_s",
    }),
    "visual-search": frozenset({
        "endpoint", "model_alias", "hf_model_id", "hf_home", "device",
        "auto_cuda_fallback", "timeout_s", "batch_size", "batch_max_tokens",
    }),
    "vector-search": frozenset({
        "endpoint", "default_top_k", "default_threshold", "timeout_s",
    }),
    "navigate": frozenset({"default_timeout_s", "settle_s", "wait_snapshot_timeout_s"}),
}


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict:
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _read_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    value = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return value


def _keys(value: dict, *, allowed: frozenset[str], required: frozenset[str], path: Path) -> None:
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown or missing:
        raise ValueError(f"Invalid keys in {path}: unknown={sorted(unknown)}, missing={sorted(missing)}")


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def _positive_number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive")


def validate_search_agent_v1(config: Any) -> None:
    """Validate both the on-disk V1 config and any per-deployment overrides."""
    cfg = _mapping(config, "L5.agent.v1")
    def fields(section, names):
        keys = frozenset(names.split())
        part = _mapping(cfg[section], f"L5.agent.v1.{section}") if section else cfg
        _keys(part, allowed=keys, required=keys, path=Path("L5.agent.v1") / section)
        return part

    fields("", "provider local deepseek limits")
    if cfg["provider"] not in ("local", "deepseek"):
        raise ValueError("L5.agent.v1.provider must be local or deepseek")
    local = fields("local", "model device dtype max_new_tokens")
    remote = fields("deepseek", "base_url model key_env key_file timeout_s max_tokens")
    for section, keys in ((local, ("model", "device", "dtype")),
                          (remote, ("base_url", "model", "key_env", "key_file"))):
        if any(not isinstance(section[k], str) or not section[k].strip() for k in keys):
            raise ValueError("L5.agent.v1 model parameters must be nonempty strings")
    if not remote["key_env"].isidentifier():
        raise ValueError("Expected an environment variable name in L5.agent.v1.deepseek.key_env")
    _positive_number(remote["timeout_s"], "L5.agent.v1.deepseek.timeout_s")
    positive = "json_attempts max_actions max_snapshot_checks max_candidates min_return_calls"
    nonnegative = "max_visits max_context_checks max_local_moves border_px"
    switches = "approach_on_live allow_partial_stop"
    distances = ("same_instance_xy_m same_instance_z_m min_detail_ratio yaw_step_deg "
                 "stop_distance_m approach_tolerance_m approach_increment_m min_approach_m")
    limits = fields("limits", " ".join((positive, nonnegative, switches, distances)))
    for name in switches.split():
        if type(limits[name]) is not bool:
            raise ValueError(f"L5.agent.v1.{name} must be a boolean")
    for name in distances.split():
        _positive_number(limits[name], f"L5.agent.v1.{name}")
    for name, value in {**{k: limits[k] for k in (positive+" "+nonnegative).split()},
                        "max_new_tokens": local["max_new_tokens"], "max_tokens": remote["max_tokens"]}.items():
        if type(value) is not int or value < (0 if name in nonnegative.split() else 1):
            raise ValueError(f"Invalid L5.agent.v1 integer {name}")
    if limits["min_return_calls"] < 2 or limits["yaw_step_deg"] > 180 or limits["min_detail_ratio"] > 1:
        raise ValueError("Invalid L5.agent.v1 action budget, yaw or view quality limit")


def _validate_anchor_thresholds(quality: dict[str, Any]) -> None:
    for key in ANCHOR_OBSERVATION_KEYS:
        value = quality[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"L4.plan-anchors.{key} must be a finite number")
    if not 0 <= quality["min_distance_m"] < quality["max_distance_m"]:
        raise ValueError("L4.plan-anchors requires 0 <= min_distance_m < max_distance_m")
    for key in ("min_in_frame_fraction", "min_observation_score"):
        if not 0 < quality[key] <= 1:
            raise ValueError(f"L4.plan-anchors.{key} must be in (0, 1]")
    if quality["min_visible_pixels"] <= 0:
        raise ValueError("L4.plan-anchors.min_visible_pixels must be positive")


def validate_region_settings(settings: dict[str, Any]) -> None:
    prefix = "L4.plan-anchors.region_planning"
    _mapping(settings, prefix)
    _keys(settings, allowed=REGION_KEYS, required=REGION_KEYS, path=Path(prefix))
    if type(settings["start_component_only"]) is not bool:
        raise ValueError(f"{prefix}.start_component_only must be boolean")
    weights = _mapping(settings["score_weights"], f"{prefix}.score_weights")
    names = frozenset({"visibility", "members", "margin", "detail"})
    _keys(weights, allowed=names, required=names, path=Path(f"{prefix}.score_weights"))
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values())
            or not 0 < sum(weights.values()) < math.inf):
        raise ValueError(f"{prefix}.score_weights must be nonnegative with a finite positive sum")
    for key in REGION_KEYS - {"start_component_only", "score_weights"}:
        n = settings[key]
        name = f"{prefix}.{key}"
        if type(n) not in (int, float) or not math.isfinite(n):
            raise ValueError(f"{name} must be finite")
        if key in ("station_spacing_m", "max_link_gap_m", "frame_margin", "min_visible_member_fraction"):
            if n < 0:
                raise ValueError(f"{name} must be nonnegative")
        else:
            _positive_number(n, name)
        if key in ("audit_width", "sample_width") and (type(n) is not int or not 8 <= n <= 4096):
            raise ValueError(f"{name} must be an integer in [8, 4096]")
    if settings["frame_margin"] >= 0.5:
        raise ValueError(f"{prefix}.frame_margin must be below 0.5")
    for key in ("min_visible_fraction", "min_visible_member_fraction"):
        if settings[key] > 1:
            raise ValueError(f"{prefix}.{key} must be at most 1")
    if settings["detail_saturation"] < 1:
        raise ValueError(f"{prefix}.detail_saturation must be at least 1")
    if not 1 <= settings["yaw_step_deg"] <= 360:
        raise ValueError(f"{prefix}.yaw_step_deg must be in [1, 360]")
    if settings["audit_width"] < settings["sample_width"]:
        raise ValueError(f"{prefix}.audit_width must be >= sample_width")


def anchor_observation_quality(plan: dict[str, Any]) -> dict[str, float]:
    """Resolve missing thresholds for direct Python calls and older camera exports."""
    if not all(key in plan for key in ANCHOR_OBSERVATION_KEYS):
        plan = {**load_config(select_maps=False).l4["plan-anchors"], **plan}
    _validate_anchor_thresholds(plan)
    return {key: plan[key] for key in ANCHOR_OBSERVATION_KEYS}


def _http_endpoint(value: Any, name: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an HTTP URL with a port")
    parsed = urlparse(value)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{name} has an invalid port") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname or port is None:
        raise ValueError(f"{name} must be an HTTP URL with a port")


@dataclass(frozen=True)
class Falhv2Config:
    path: Path
    robot: str | None
    runtime: dict[str, Any]
    l2: dict[str, Any]
    l3: dict[str, Any]
    l4: dict[str, Any]
    l5: dict[str, Any]
    platform: dict[str, Any]
    dashboard: dict[str, Any]
    session: dict[str, Any] | None = None

    def capability_config(self) -> dict[str, Any]:
        """Compose the layer-owned configuration for L4 APIs."""
        return {
            **self.runtime,
            **self.l3,
            **self.l4,
            "map_session": self.session,
            "robot_adapter": {
                "rpc_endpoint": self.l2["rpc_endpoint"],
                "stream_endpoint": self.l2["stream_endpoint"],
            },
        }

    def adapter_config(self) -> dict[str, Any]:
        ros2 = dict(self.platform.get("ros2", {}))
        ros2.update({key: self.l2[key] for key in L2_TIMING_KEYS})
        return {
            **self.platform,
            "ros2": ros2,
            "stream_endpoint": self.l2["stream_endpoint"],
            "max_grid_age_s": self.l2["max_grid_age_s"],
            "max_telemetry_age_s": self.l2["max_telemetry_age_s"],
        }


def default_config_path() -> Path:
    """CLI override takes precedence; otherwise use env, then packaged default."""
    return Path(os.environ.get("FALHV2_CONFIG") or config_path("falhv2.yaml"))


def load_config(path: str | Path | None = None, *, robot_override: str | None = None,
                session: dict | None = None, use_session: bool = True,
                select_maps: bool = True) -> Falhv2Config:
    """Read one root config and its explicit layer files."""
    root_path = Path(path or default_config_path()).expanduser().resolve()
    root = _read_mapping(root_path)
    _keys(root, allowed=frozenset({"version", "robot", "layers", "runtime", "dashboard"}),
          required=frozenset({"version", "robot", "layers", "runtime"}), path=root_path)
    if type(root["version"]) is not int or root["version"] != 1:
        raise ValueError(f"Unsupported FALHv2 configuration version in {root_path}")
    robot = robot_override or root["robot"]
    if not isinstance(robot, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", robot):
        raise ValueError("robot must be a simple robot name")

    refs = _mapping(root["layers"], "layers")
    _keys(refs, allowed=frozenset(LAYER_NAMES), required=frozenset(LAYER_NAMES), path=root_path)
    runtime = _mapping(root["runtime"], "runtime")
    _keys(runtime, allowed=frozenset({"models_dir", "outputs_dir"}),
          required=frozenset({"models_dir", "outputs_dir"}), path=root_path)
    for key, value in runtime.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"runtime.{key} must be a nonempty path")
    dashboard = _mapping(root.get("dashboard", {}), "dashboard")
    _keys(dashboard, allowed=frozenset(DASHBOARD_DEFAULTS), required=frozenset(), path=root_path)
    for key, value in dashboard.items():
        if key == "enabled":
            if type(value) is not bool:
                raise ValueError("dashboard.enabled must be a boolean")
        else:
            _positive_number(value, f"dashboard.{key}")
    dashboard = {**DASHBOARD_DEFAULTS, **dashboard}

    sections: dict[str, dict[str, Any]] = {}
    for name in LAYER_NAMES:
        ref = refs[name]
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(f"layers.{name} must name a YAML file")
        layer_path = (root_path.parent / ref).resolve()
        layer = _read_mapping(layer_path)
        required = frozenset({"enabled"}) if name == "L5" else LAYER_KEYS[name]
        _keys(layer, allowed=LAYER_KEYS[name], required=required, path=layer_path)
        sections[name] = layer

    l2, l3, l4, l5 = (sections[name] for name in LAYER_NAMES)
    for key in ("rpc_endpoint", "stream_endpoint"):
        if not isinstance(l2[key], str) or not l2[key].startswith("ipc://"):
            raise ValueError(f"L2.{key} must use ipc://")
    for key in L2_KEYS - {"rpc_endpoint", "stream_endpoint"}:
        _positive_number(l2[key], f"L2.{key}")
    l3_path = (root_path.parent / refs["L3"]).resolve()
    for name, required in L3_SUBKEYS.items():
        _keys(_mapping(l3[name], f"L3.{name}"), allowed=required, required=required, path=l3_path)
    from falhv2.map_maintainer.object_map.instance_mapping.config import load_config as load_object_map_config
    load_object_map_config(_mapping(l3["object_map"], "L3.object_map"), models_dir=runtime["models_dir"])
    if type(l3["map_maintainer"]["reset_dual_map_on_start"]) is not bool:
        raise ValueError("L3.map_maintainer.reset_dual_map_on_start must be a boolean")
    factory = l3["map_maintainer"]["object_algorithm_factory"]
    if factory is not None and (not isinstance(factory, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", factory)):
        raise ValueError("L3.map_maintainer.object_algorithm_factory must be module:function or null")
    for name, value in l3["maps"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"L3.maps.{name} must be a nonempty path")
    # Accept both generations of retired Valen settings in existing deployments.
    valen = _mapping(l4["visual-search"], "L4.visual-search")
    for key in ("predicate_min", "bbox_min", "instant_predicate_min", "instant_bbox_min"):
        valen.pop(key, None)
    for name, required in L4_SUBKEYS.items():
        allowed = required | {"region_planning"} if name == "plan-anchors" else required
        _keys(_mapping(l4[name], f"L4.{name}"), allowed=allowed, required=required,
              path=(root_path.parent / refs["L4"]).resolve())
    if "region_planning" in l4["plan-anchors"]:
        validate_region_settings(l4["plan-anchors"]["region_planning"])
    _validate_anchor_thresholds(l4["plan-anchors"])
    for name in ("visual-search", "vector-search"):
        _http_endpoint(l4[name]["endpoint"], f"L4.{name}.endpoint")
    for key in ("batch_size", "batch_max_tokens"):
        value = l4["visual-search"][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"L4.visual-search.{key} must be a positive integer")
    if type(l5["enabled"]) is not bool:
        raise ValueError("L5.enabled must be a boolean")
    if l5["enabled"] and "agent" not in l5:
        raise ValueError("L5.enabled requires L5.agent configuration for AgentDecisionEngine")
    if "agent" in l5:
        agent_cfg = _mapping(l5["agent"], "L5.agent")
        allowed_agent = frozenset({
            "max_visits", "max_active_steps", "enable_enroute_refresh",
            "corridor_radius_m", "auto_plan", "allow_navigation", "llm", "engine", "v1",
        })
        _keys(agent_cfg, allowed=allowed_agent, required=frozenset(),
              path=(root_path.parent / refs["L5"]).resolve())
        engine = agent_cfg.get("engine", "active_search")
        if engine not in ("active_search", "search_agent_v1"):
            raise ValueError("Unknown L5.agent.engine")
        if "v1" in agent_cfg or engine == "search_agent_v1":
            validate_search_agent_v1(agent_cfg.get("v1"))
        for int_key in ("max_visits", "max_active_steps"):
            if int_key in agent_cfg and (type(agent_cfg[int_key]) is not int or agent_cfg[int_key] < 0):
                raise ValueError(f"L5.agent.{int_key} must be a nonnegative integer")
        if "corridor_radius_m" in agent_cfg:
            _positive_number(agent_cfg["corridor_radius_m"], "L5.agent.corridor_radius_m")
        for bool_key in ("enable_enroute_refresh", "auto_plan", "allow_navigation"):
            if bool_key in agent_cfg and type(agent_cfg[bool_key]) is not bool:
                raise ValueError(f"L5.agent.{bool_key} must be a boolean")
        if "llm" in agent_cfg:
            llm_cfg = _mapping(agent_cfg["llm"], "L5.agent.llm")
            _keys(llm_cfg, allowed=frozenset({"enabled", "base_url", "api_key", "model", "vision", "timeout_s"}),
                  required=frozenset(), path=(root_path.parent / refs["L5"]).resolve())
        l5["agent"] = agent_cfg
    http = _mapping(l5.get("http", {}), "L5.http")
    _keys(http, allowed=frozenset(HTTP_DEFAULTS), required=frozenset(),
          path=(root_path.parent / refs["L5"]).resolve())
    http = {**HTTP_DEFAULTS, **http}
    if type(http["enabled"]) is not bool:
        raise ValueError("L5.http.enabled must be a boolean")
    if type(http["port"]) is not int or not 1 <= http["port"] <= 65535:
        raise ValueError("L5.http.port must be an integer in [1, 65535]")
    try:
        http["host"] = str(IPv4Address(str(http["host"])))
    except ValueError as exc:
        raise ValueError("L5.http.host must be an IPv4 address") from exc
    l5["http"] = http

    platform_path = root_path.parent / "robots" / f"{robot}.yaml"
    platform = _read_mapping(platform_path) if platform_path.is_file() else {}
    if robot != "mock" and not platform:
        raise FileNotFoundError(f"Robot config not found: {platform_path}")
    if platform:
        _keys(platform, allowed=frozenset({"robot_spec", "ros2"}),
              required=frozenset({"robot_spec", "ros2"}), path=platform_path)
        ros2 = _mapping(platform["ros2"], "robot.ros2")
        overlap = set(ros2) & L2_KEYS
        if overlap:
            raise ValueError(f"Generic L2 timing keys belong in {refs['L2']}: {sorted(overlap)}")
        if "odom_history_s" in ros2:
            _positive_number(ros2["odom_history_s"], "robot.ros2.odom_history_s")
        if "historical_rgbd_max_age_ms" in ros2:
            age = ros2["historical_rgbd_max_age_ms"]
            _positive_number(age, "robot.ros2.historical_rgbd_max_age_ms")
            if ros2.get("odom_history_s", 0) * 1000 < age + l2["odom_slop_ms"]:
                raise ValueError("odom_history_s must cover RGB-D age and odometry skew")
            # Both the ROS producer and downstream stream readers consume L2.
            l2 = {**l2, "max_frame_age_ms": age}
            ros2["live_tf_pose"] = True
    if select_maps:
        from falhv2.map_maintainer.session import read_config_session
        from falhv2.map_maintainer.workspace import map_paths, resolve_session

        if session is None and use_session:
            session = read_config_session(root_path)
        directory = resolve_session(l2, session or {})
        if directory is not None:
            l3 = map_paths(l3, directory)
            if session and session.get("source") == "replay":
                session = {**session, "state_path": str(directory / "replay-state.json")}
            if session and session.get("map") not in {None, "empty"}:
                output = str(directory / "outputs")
                runtime = {**runtime, "outputs_dir": output}
                l3["object_map"] = {**l3["object_map"], "live": {
                    **l3["object_map"]["live"], "output_root": str(directory / "outputs/object_map"),
                }}

    return Falhv2Config(root_path, robot, runtime, l2, l3, l4, l5, platform, dashboard, session)
