"""Load and validate the root, layer, and robot configuration files once."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

import yaml

from falhv2.paths import config_path


LAYER_NAMES = ("L2", "L3", "L4", "L5")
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
    "L3": frozenset({"maps", "map_maintainer", "snapshot_maintainer"}),
    "L4": frozenset({"planner", "valen", "vector_query", "navigation"}),
    "L5": frozenset({"enabled"}),
}
L3_SUBKEYS = {
    "maps": frozenset({"object_db", "snapshot_db", "snapshots_dir"}),
    "map_maintainer": frozenset({"reset_dual_map_on_start", "object_algorithm_factory"}),
    "snapshot_maintainer": frozenset({
        "xy_tol_m", "yaw_tol_deg",
        "max_linear_speed_mps", "max_angular_speed_rps", "max_step_xy_m",
        "max_step_yaw_deg", "min_steady_frames", "reload_interval_s",
    }),
}
L4_SUBKEYS = {
    "planner": frozenset({
        "yaw_step_deg", "observation_workers", "observation_executor",
        "selection_time_limit_s", "audit_sample_grid", "max_audit_retries",
        "same_cost_repair_time_limit_s", "use_live_db_camera_calibration",
        "sync_l2_grid_on_replan",
    }),
    "valen": frozenset({
        "endpoint", "model_alias", "hf_model_id", "hf_home", "device",
        "auto_cuda_fallback", "predicate_min", "bbox_min", "timeout_s",
    }),
    "vector_query": frozenset({
        "endpoint", "default_top_k", "default_threshold", "timeout_s",
    }),
    "navigation": frozenset({"default_timeout_s", "settle_s", "wait_snapshot_timeout_s"}),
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
    legacy: dict[str, Any] | None = None

    def capability_config(self) -> dict[str, Any]:
        """Flat view for existing L4 APIs; file ownership remains layer-specific."""
        if self.legacy is not None:
            return dict(self.legacy)
        return {
            **self.runtime,
            **self.l3,
            **self.l4,
            "robot_adapter": {
                "rpc_endpoint": self.l2["rpc_endpoint"],
                "stream_endpoint": self.l2["stream_endpoint"],
            },
        }

    def adapter_config(self) -> dict[str, Any]:
        if self.legacy is not None:
            raise ValueError("A layered root config is required to start L2")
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


def load_config(path: str | Path | None = None, *, robot_override: str | None = None) -> Falhv2Config:
    """Read one root config and its explicit layer files.

    Legacy flat configs remain accepted only for the older offline CLI/tests.
    """
    root_path = Path(path or default_config_path()).expanduser().resolve()
    root = _read_mapping(root_path)
    if "layers" not in root and ("world_db" in root or "maps" in root):
        if robot_override is not None:
            raise ValueError("A legacy flat config cannot select a robot")
        return Falhv2Config(root_path, None, {}, {}, {}, {}, {}, {}, legacy=root)

    _keys(root, allowed=frozenset({"version", "robot", "layers", "runtime"}),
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

    sections: dict[str, dict[str, Any]] = {}
    for name in LAYER_NAMES:
        ref = refs[name]
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(f"layers.{name} must name a YAML file")
        layer_path = (root_path.parent / ref).resolve()
        layer = _read_mapping(layer_path)
        _keys(layer, allowed=LAYER_KEYS[name], required=LAYER_KEYS[name], path=layer_path)
        sections[name] = layer

    l2, l3, l4, l5 = (sections[name] for name in LAYER_NAMES)
    for key in ("rpc_endpoint", "stream_endpoint"):
        if not isinstance(l2[key], str) or not l2[key].startswith("ipc://"):
            raise ValueError(f"L2.{key} must use ipc://")
    for key in L2_KEYS - {"rpc_endpoint", "stream_endpoint"}:
        _positive_number(l2[key], f"L2.{key}")
    for name, allowed in L3_SUBKEYS.items():
        _keys(_mapping(l3[name], f"L3.{name}"), allowed=allowed, required=allowed,
              path=(root_path.parent / refs["L3"]).resolve())
    if type(l3["map_maintainer"]["reset_dual_map_on_start"]) is not bool:
        raise ValueError("L3.map_maintainer.reset_dual_map_on_start must be a boolean")
    factory = l3["map_maintainer"]["object_algorithm_factory"]
    if factory is not None and (not isinstance(factory, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", factory)):
        raise ValueError("L3.map_maintainer.object_algorithm_factory must be module:function or null")
    for name, value in l3["maps"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"L3.maps.{name} must be a nonempty path")
    for name, allowed in L4_SUBKEYS.items():
        _keys(_mapping(l4[name], f"L4.{name}"), allowed=allowed, required=allowed,
              path=(root_path.parent / refs["L4"]).resolve())
    for name in ("valen", "vector_query"):
        _http_endpoint(l4[name]["endpoint"], f"L4.{name}.endpoint")
    if type(l5["enabled"]) is not bool or l5["enabled"]:
        raise ValueError("L5.enabled must be false until an AgentDecisionEngine is installed")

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
    return Falhv2Config(root_path, robot, runtime, l2, l3, l4, l5, platform)
