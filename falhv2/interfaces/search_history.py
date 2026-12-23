"""Folder-based HTTP search records, separate from optional L4 exports."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import fcntl
import json
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

from falhv2.paths import runtime_root
from .history_html import detail_page, index_page, index_row


_LOG = logging.getLogger(__name__)


def history_path() -> Path:
    return runtime_root() / "data" / "http_history"


def _folders(root, call_id=None):
    """Only published folders, newest dates and sequence numbers first."""
    pattern = f"{call_id:08d}_*" if call_id is not None else "[0-9]*_*"
    for day in sorted(root.glob("????-??-??"), reverse=True):
        for folder in sorted(day.glob(pattern), reverse=True):
            if (folder / "meta.json").is_file():
                yield folder


def _summary(folder):
    record = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    record["request"] = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    return record


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _publish(root, meta, request, response_json):
    stamp = datetime.fromisoformat(meta["started_at"])
    day = root / stamp.date().isoformat()
    day.mkdir(mode=0o700, exist_ok=True)
    route = meta["endpoint"].rsplit("/", 1)[-1]
    query = (request or {}).get("query")
    slug = re.sub(r"[^\w-]+", "_", query).strip("_")[:32] if isinstance(query, str) else ""
    state = "命中" if meta["success"] else "未命中"
    if meta["http_status"] != 200:
        state = f'错误{meta["http_status"]}'
    name = f'{meta["id"]:08d}_{stamp:%H-%M-%S}_{route}_{slug or "无查询词"}_{state}'
    response = json.loads(response_json)
    with TemporaryDirectory(dir=day, prefix=".writing-") as scratch:
        folder = Path(scratch)
        _write_json(folder / "meta.json", meta)
        _write_json(folder / "request.json", request)
        (folder / "response.json").write_text(response_json, encoding="utf-8")
        images = {}
        for field, filename in (("image_base64", "rgb.png"), ("bbox_base64", "bbox.png")):
            encoded = response.get(field)
            if not isinstance(encoded, str) or not encoded:
                continue
            try:
                png = base64.b64decode(encoded, validate=True)
            except ValueError:
                continue
            if png.startswith(b"\x89PNG\r\n\x1a\n"):
                (folder / filename).write_bytes(png)
                images[field] = filename
        (folder / "查看.html").write_text(detail_page(meta, request, response, images), encoding="utf-8")
        folder.rename(day / name)


def _refresh_index(root):
    recent = []
    for folder in _folders(root):
        try:
            recent.append(index_row(folder.relative_to(root), _summary(folder)))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            _LOG.warning("Skipping unreadable HTTP history folder %s", folder)
        if len(recent) == 50:
            break
    page = root / ".index.tmp"
    page.write_text(index_page(recent), encoding="utf-8")
    page.replace(root / "index.html")


def write_record(meta, request, response_json):
    root = history_path()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Share numbering and index updates across handler threads and API processes.
    with (root / ".sequence").open("a+", encoding="ascii") as counter:
        fcntl.flock(counter, fcntl.LOCK_EX)
        counter.seek(0)
        last = counter.read().strip()
        last_id = int(last) if last else max((int(p.name.split("_", 1)[0]) for p in _folders(root)), default=0)
        call_id = meta.get("id", last_id + 1)
        if "id" in meta and next(_folders(root, call_id), None) is not None:
            return
        if call_id > last_id:
            counter.seek(0)
            counter.truncate()
            counter.write(str(call_id))
            counter.flush()
        _publish(root, dict(meta, id=call_id), request, response_json)
        _refresh_index(root)


class SearchCall:
    """One POST, timed from dispatch through response serialization."""

    def __init__(self, endpoint: str):
        self.start = perf_counter()
        self.started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        self.endpoint = endpoint
        self.request = None

    def capture(self, payload, fields):
        # Snapshot supported fields before trimming the query or adding defaults.
        if isinstance(payload, dict):
            params = {key: value for key, value in payload.items() if key in fields}
            try:
                json.dumps(params, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (ValueError, RecursionError):
                return
            self.request = params

    def save(self, code, success, response_json):
        meta = dict(started_at=self.started_at, endpoint=self.endpoint, http_status=code,
                    success=success, elapsed_ms=round((perf_counter() - self.start) * 1000, 3))
        try:
            write_record(meta, self.request, response_json)
        except Exception:
            # A local disk or preview failure must never suppress the HTTP response.
            _LOG.exception("Could not save HTTP search history")


def read_history(*, limit=20, call_id=None):
    """Summaries skip the response file and its potentially large inline images."""
    records = []
    for folder in _folders(history_path(), call_id):
        record = _summary(folder)
        if call_id is not None:
            record["response"] = json.loads((folder / "response.json").read_text(encoding="utf-8"))
            return [record]
        records.append(record)
        if len(records) == limit:
            break
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(prog="falhv2 search-history", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, default=20, help="Number of recent summaries (default 20)")
    group.add_argument("--id", type=int, help="Show one full record including the response and any images")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        records = read_history(limit=args.limit, call_id=args.id)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.id is not None and not records:
        parser.error(f"No HTTP search record with id {args.id}")
    print(json.dumps(records if args.id is None else records[0], ensure_ascii=False, indent=2))
    return 0
