"""Search or view an exported instance map."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from falhv2.config import default_config_path, load_config as load_system_config
from .config import load_config
from .semantics.search import query_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="FALHv2 root configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    query = commands.add_parser("query", help="Rank exported instances by a text query")
    query.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    query.add_argument("map", type=Path)
    query.add_argument("text")
    query.add_argument("--top", type=int)
    query.add_argument("--threshold", type=float)
    query.add_argument("--include-absent", action=argparse.BooleanOptionalAction, default=None)
    query.add_argument("--use-templates", action=argparse.BooleanOptionalAction, default=None)
    query.add_argument("--device")
    serve = commands.add_parser("serve", help="Open an exported map in Viser")
    serve.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    serve.add_argument("map", type=Path)
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--api-port", type=int)
    serve.add_argument("--device")
    args = parser.parse_args(argv)
    system = load_system_config(args.config or default_config_path())
    settings = load_config(system.l3["object_map"], models_dir=system.runtime["models_dir"]).search
    if args.command == "query":
        rows = query_snapshot(
            args.map, args.text, device=args.device or settings.device,
            top=args.top if args.top is not None or settings.complete_search else 5,
            complete_search=settings.complete_search,
            evidence_check=settings.evidence_check,
            bilingual_check=settings.bilingual_check,
            threshold=args.threshold if args.threshold is not None else (
                settings.text_threshold if settings.complete_search else None),
            include_absent=settings.include_absent if args.include_absent is None else args.include_absent,
            general_search=settings.general_search,
            verify_matches=settings.verify_matches, use_label_vectors=settings.use_label_vectors,
            use_templates=settings.use_templates if args.use_templates is None else args.use_templates,
        )
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        from .debug.search_viewer import serve_search

        overrides = {name: value for name in ("device", "host", "port", "api_port")
                     if (value := getattr(args, name)) is not None}
        if args.api_port is not None:
            overrides["http_enabled"] = True
        serve_search(args.map, settings=replace(settings, **overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
