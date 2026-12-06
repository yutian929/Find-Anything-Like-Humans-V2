"""Robot-independent, persistent dual-map service entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import yaml

from falhv2.paths import config_path, resolve_path, runtime_root


ROOT = runtime_root()


def _resolve(raw: str) -> Path:
    return resolve_path(raw)


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=config_path("falhv2.yaml"))
    parser.add_argument("--reset-objects", action="store_true")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    app = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    from falhv2.robot_adapter.client import RobotAdapterClient
    client = RobotAdapterClient(app["robot_adapter"]["rpc_endpoint"])
    health = client.health()
    if health.get("protocol_version") != 1:
        raise RuntimeError("Robot adapter protocol version mismatch")

    perception_path = _resolve(app["map_maintainer"]["perception_config"])
    cfg = yaml.safe_load(perception_path.read_text(encoding="utf-8"))
    cfg["maps"] = app["maps"]
    cfg["input"]["rgbd_endpoint"] = client.stream_endpoint
    cfg["input"]["rgbd_topic"] = "rgbd.pose"
    cfg["input"]["grid_topic"] = "slam.grid"
    cfg.setdefault("ros_bridge", {})["launch"] = False
    cfg["world_db"]["path"] = app["maps"]["object_db"]
    cfg["world_db"]["reset_instances_on_start"] = bool(args.reset_objects)
    cfg["vector_query_api"]["port"] = 18761
    if args.max_frames is not None:
        cfg["runtime"]["max_frames"] = args.max_frames

    from falhv2.map_maintainer.object.maintainer import run_daemon
    return run_daemon(cfg)


def _stop(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    raise SystemExit(main())
