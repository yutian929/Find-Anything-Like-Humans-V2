"""Start a concrete L2 adapter; only this module knows robot names."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import signal
import yaml

from falhv2.paths import config_path
from .base import DEFAULT_RPC_ENDPOINT

from .ipc_server import serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("robot", choices=("realman", "mock"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--endpoint")
    args = parser.parse_args(argv)
    path = args.config or config_path(f"robots/{args.robot}.yaml")
    if path.is_file():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        cfg = {}
    app = yaml.safe_load(config_path("falhv2.yaml").read_text(encoding="utf-8")) or {}
    endpoint = args.endpoint or app.get("robot_adapter", {}).get("rpc_endpoint", DEFAULT_RPC_ENDPOINT)
    if args.robot == "mock" and args.endpoint:
        suffix = hashlib.sha256(endpoint.encode()).hexdigest()[:12]
        cfg["stream_endpoint"] = f"ipc:///tmp/falhv2_mock_stream_{suffix}.ipc"
    if args.robot == "realman":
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
