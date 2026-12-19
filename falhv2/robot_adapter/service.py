"""Start a concrete L2 adapter; only this module knows robot names."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import signal

from falhv2.config import load_config

from .ipc_server import serve


REALMAN_PROFILES = ("realman", "jicheng")
SUPPORTED_ROBOTS = (*REALMAN_PROFILES, "mock")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("robot", nargs="?", choices=SUPPORTED_ROBOTS)
    parser.add_argument("--config", type=Path, help="Root falhv2.yaml")
    parser.add_argument("--endpoint")
    args = parser.parse_args(argv)
    app = load_config(args.config, robot_override=args.robot)
    robot = app.robot
    if robot not in SUPPORTED_ROBOTS:
        parser.error(f"unsupported robot: {robot}")
    cfg = app.adapter_config()
    endpoint = args.endpoint or app.l2["rpc_endpoint"]
    if robot == "mock" and args.endpoint:
        suffix = hashlib.sha256(endpoint.encode()).hexdigest()[:12]
        cfg["stream_endpoint"] = f"ipc:///tmp/falhv2_mock_stream_{suffix}.ipc"
    if robot in REALMAN_PROFILES:
        from .adapters.realman import RealManAdapter
        adapter = RealManAdapter(cfg)
    else:
        from .adapters.mock import MockRobotAdapter
        adapter = MockRobotAdapter(cfg)

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        serve(adapter, endpoint=endpoint)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
