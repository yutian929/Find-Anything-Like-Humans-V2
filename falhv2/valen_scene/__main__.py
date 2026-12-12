"""Run from the feature checkout using python -m falhv2.valen_scene."""
import argparse
import json
from pathlib import Path

from . import annotations, application, dataset, ingest, pack, training, workspace


def main():
    parser = argparse.ArgumentParser(description="Valen 现场微调工具")
    parser.add_argument("--work", type=Path, default=Path("outputs/valen-scene"), help="数据工作目录")
    commands = parser.add_subparsers(dest="command", required=True)
    workspace.register(commands)
    ingest.register(commands)
    pack.register(commands)
    annotations.register(commands)
    dataset.register(commands)
    training.register(commands)
    application.register(commands)
    args = parser.parse_args()
    try:
        result = args.run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"错误 · {error}\n")
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
