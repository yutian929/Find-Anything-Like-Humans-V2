"""Optional JSON API for the same instance search used by the browser."""

from contextlib import contextmanager
from errno import EADDRINUSE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from threading import Thread

from ..config import SearchOptions
from ..storage.snapshot import _numpy_json
from ..semantics.search import matched_ids, text_result_method, validate_threshold


_LOG = logging.getLogger(__name__)


def search_response(search, payload, settings=None):
    settings = search.resolve_settings(settings or SearchOptions())
    if not isinstance(payload, dict) or "text" not in payload or "instance_id" in payload:
        raise ValueError("Provide a text query")
    include_absent = payload.get("include_absent", settings.include_absent)
    use_templates = payload.get("use_templates", settings.use_templates)
    if type(include_absent) is not bool or type(use_templates) is not bool:
        raise ValueError("include_absent and use_templates must be booleans")
    top = payload.get("top")
    if top is not None and (type(top) is not int or top < 1):
        raise ValueError("top must be a positive integer")

    options = dict(include_absent=include_absent, include_unscored=True)
    threshold = validate_threshold(payload.get("threshold", settings.text_threshold))
    rows = search.rank_text(payload["text"], use_templates=use_templates, **options)
    results = rows[:top]
    return {
        "method": text_result_method(search.text_method, rows),
        "query_source": "text",
        "threshold": threshold,
        "eligible_count": len(rows),
        "scored_count": sum(row["score"] is not None for row in rows),
        "matched_ids": matched_ids(results, threshold),
        "results": results,
    }


@contextmanager
def serve_api(search, host, port, *, settings=None):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def _json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=_numpy_json).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/api/query":
                self._json(404, {"error": "Unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Provide a JSON body of up to 16 KiB")
                payload = json.loads(self.rfile.read(length))
                response = search_response(search, payload, settings)
            except (ValueError, RecursionError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception:
                _LOG.exception("Semantic query failed")
                self._json(500, {"error": "Semantic query failed. See server log."})
            else:
                self._json(200, response)

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        if exc.errno == EADDRINUSE:
            raise SystemExit(
                f"Semantic query API port {host}:{port} is already in use. "
                "Choose a different --api-port or omit --api-port to start only the web viewer."
            ) from None
        raise

    with server:
        worker = Thread(target=server.serve_forever, name="semantic-search-api", daemon=True)
        worker.start()
        print(f"Semantic query API: http://{host}:{server.server_port}/api/query", flush=True)
        try:
            yield
        finally:
            server.shutdown()
            worker.join()
