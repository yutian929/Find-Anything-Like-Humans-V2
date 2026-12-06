"""Start a concrete L2 adapter; only this module knows robot names."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal

from falhv2.paths import config_path

from .ipc_server import serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("robot", choices=("realman", "mock"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--port", type=int, default=18760)
    args = parser.parse_args(argv)
    path = args.config or config_path(f"robots/{args.robot}.yaml")
    if path.is_file():
        import yaml
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        cfg = {}
    if args.robot == "mock" and args.port != 18760:
        cfg["stream_endpoint"] = f"ipc:///tmp/falhv2_mock_stream_{args.port}.ipc"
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
        serve(adapter, port=args.port)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
