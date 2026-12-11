"""Load the configured object-map plugin and run both L3 workers."""
from __future__ import annotations

import importlib
from typing import Any

from falhv2.map_maintainer.object_map.contracts import ObjectMapAlgorithm


def load_algorithm(cfg: dict[str, Any]) -> ObjectMapAlgorithm:
    """Load a module:function factory after config validation and before map reset.

    The factory receives the effective L3/L4 config and returns an object with
    process_frame(frame, grid, previous_boxes) -> ObjectMapUpdate | None.
    """
    spec = cfg["map_maintainer"].get("object_algorithm_factory")
    if not spec:
        raise RuntimeError(
            "L3 object_map algorithm is TODO: configure "
            "map_maintainer.object_algorithm_factory before starting map-daemon"
        )
    module_name, function_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), function_name)
    if not callable(factory):
        raise TypeError(f"Object algorithm factory {spec} is not callable")
    algorithm = factory(cfg)
    if not callable(getattr(algorithm, "process_frame", None)):
        raise TypeError(f"Object algorithm factory {spec} did not return an ObjectMapAlgorithm")
    return algorithm


def run_daemon(cfg: dict[str, Any]) -> int:
    """Run both maps in parallel; fail before reset if the algorithm is absent."""
    algorithm = load_algorithm(cfg)
    from falhv2.robot_adapter.client import RobotAdapterClient
    from falhv2.map_maintainer.online import run_parallel_map_daemon

    if (cfg.get("map_session") or {}).get("source") == "replay":
        return run_parallel_map_daemon(cfg, algorithm)

    rpc = cfg["robot_adapter"]["rpc_endpoint"]
    health = RobotAdapterClient(rpc, timeout_s=2.0).health()
    if int(health.get("protocol_version", -1)) != 2:
        raise RuntimeError("L2 robot adapter protocol version is not 2")
    if health.get("stream_endpoint") != cfg["robot_adapter"]["stream_endpoint"]:
        raise RuntimeError("L2 stream endpoint differs from the configured L3 endpoint")
    return run_parallel_map_daemon(cfg, algorithm)
