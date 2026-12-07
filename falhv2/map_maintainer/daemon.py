"""Robot-independent, persistent dual-map service entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
from urllib.parse import urlparse
import yaml

from falhv2.paths import config_path, models_root, resolve_model_path, resolve_path, runtime_root


ROOT = runtime_root()


def _resolve(raw: str) -> Path:
    return resolve_path(raw)


def _parse_endpoint_host_port(endpoint: str, default_host: str = "127.0.0.1", default_port: int = 18761) -> tuple[str, int]:
    parsed = urlparse(endpoint)
    return parsed.hostname or default_host, int(parsed.port or default_port)


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _stop)
    parser = argparse.ArgumentParser(prog="falhv2 map-daemon", description="Run the persistent dual-map maintainer daemon.")
    parser.add_argument("--config", type=Path, default=config_path("falhv2.yaml"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reset-objects", dest="reset_objects", action="store_true", default=None,
                       help="Clear persisted global_instances on startup (overrides falhv2.yaml)")
    group.add_argument("--keep-objects", dest="reset_objects", action="store_false",
                       help="Keep persisted global_instances on startup (overrides falhv2.yaml)")
    parser.add_argument("--max-frames", type=int, help="Stop after processing N frames")
    args = parser.parse_args(argv)

    app = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    from falhv2.robot_adapter.client import RobotAdapterClient
    from falhv2.robot_adapter.base import PROTOCOL_VERSION
    client = RobotAdapterClient(app["robot_adapter"]["rpc_endpoint"])
    health = client.health()
    if health.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Robot adapter protocol version mismatch")

    maintainer_cfg = app.get("map_maintainer", {})
    perception_path = _resolve(maintainer_cfg["perception_config"])
    cfg = yaml.safe_load(perception_path.read_text(encoding="utf-8")) or {}
    cfg["maps"] = app["maps"]
    cfg["input"]["rgbd_endpoint"] = client.stream_endpoint
    cfg["input"]["rgbd_topic"] = "rgbd.pose"
    cfg["input"]["grid_topic"] = "slam.grid"
    cfg.setdefault("ros_bridge", {})["launch"] = False
    cfg.setdefault("world_db", {})["path"] = app["maps"]["object_db"]

    reset_objects = bool(maintainer_cfg.get("reset_objects_on_start", False)) if args.reset_objects is None else bool(args.reset_objects)
    cfg["world_db"]["reset_instances_on_start"] = reset_objects
    if "checkpoint_interval_frames" in maintainer_cfg:
        cfg["world_db"]["checkpoint_interval_frames"] = int(maintainer_cfg["checkpoint_interval_frames"])

    vec_endpoint = str(app.get("vector_query", {}).get("endpoint", "http://127.0.0.1:18761/v1/vector_query"))
    vec_host, vec_port = _parse_endpoint_host_port(vec_endpoint)
    vec_api = cfg.setdefault("vector_query_api", {})
    vec_api["host"] = vec_host
    vec_api["port"] = vec_port

    base_models_dir = models_root(app.get("models_dir") or cfg.get("models_dir"))
    for key, val in list(cfg.get("models", {}).items()):
        if isinstance(val, str) and val:
            cfg["models"][key] = resolve_model_path(val, models_dir=base_models_dir)

    if args.max_frames is not None:
        cfg.setdefault("runtime", {})["max_frames"] = args.max_frames

    from falhv2.map_maintainer.object_map.maintainer import run_daemon
    return run_daemon(cfg)


def _stop(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    raise SystemExit(main())
