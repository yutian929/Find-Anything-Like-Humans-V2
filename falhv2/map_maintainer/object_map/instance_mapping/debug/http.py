"""Optional JSON API for the same instance search used by the browser."""

from contextlib import contextmanager
from dataclasses import replace
from errno import EADDRINUSE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from threading import Lock, Thread

import msgpack
import numpy as np

from ..config import SearchOptions
from ..storage.snapshot import _numpy_json
from ..semantics.search import SnapshotSearch, matched_ids, text_result_method, validate_threshold


_LOG = logging.getLogger(__name__)


def search_response(search, payload, settings=None):
    if not isinstance(payload, dict) or "text" not in payload or "instance_id" in payload:
        raise ValueError("Provide a text query")
    settings = settings or SearchOptions()
    complete = payload.get("complete_search", settings.complete_search)
    if type(complete) is not bool:
        raise ValueError("complete_search must be boolean")
    general_search = payload.get("general_search", settings.general_search)
    if type(general_search) is not bool:
        raise ValueError("general_search must be boolean")
    settings = search.resolve_settings(replace(settings, general_search=general_search, complete_search=complete))
    include_absent = payload.get("include_absent", settings.include_absent)
    use_templates = payload.get("use_templates", settings.use_templates)
    verify_matches = payload.get("verify_matches", settings.verify_matches)
    use_label_vectors = payload.get("use_label_vectors", settings.use_label_vectors)
    use_relations = payload.get("use_relations", False)
    if type(use_relations) is not bool:
        raise ValueError("use_relations must be boolean")
    if type(verify_matches) is not bool:
        raise ValueError("verify_matches must be boolean")
    if type(use_label_vectors) is not bool:
        raise ValueError("use_label_vectors must be boolean")
    if type(include_absent) is not bool or type(use_templates) is not bool:
        raise ValueError("include_absent and use_templates must be booleans")
    top = payload.get("top")
    if top is not None and (type(top) is not int or top < 1):
        raise ValueError("top must be a positive integer")

    options = dict(include_absent=include_absent, include_unscored=True)
    if not verify_matches or not settings.verify_matches:
        options["verify_matches"] = False
    if not use_label_vectors or not settings.use_label_vectors:
        options["use_label_vectors"] = False
    if general_search or complete:
        options["general_search"] = True
        if complete:
            options["complete_search"] = True
            if settings.bilingual_check:
                options["bilingual_check"] = True
            if settings.evidence_check:
                options["evidence_check"] = True
    threshold = validate_threshold(payload.get("threshold", settings.text_threshold))
    if use_relations and verify_matches and settings.verify_matches:
        from ..semantics.spatial import rank_spatial
        if include_absent or payload.get("use_templates", False):
            raise ValueError("use_relations requires raw text and include_absent=false")
        rows = rank_spatial(search, payload["text"], use_label_vectors=use_label_vectors and settings.use_label_vectors)
    else:
        rows = search.rank_text(payload["text"], use_templates=use_templates, **options)
    method = text_result_method(search.text_method, rows)
    if use_relations and any("relation" in row for row in rows):
        from ..semantics.spatial import METHOD
        method = METHOD
    ranked = rows
    if complete:
        ranked = [row for row in rows if row["score"] is not None and row["score"] > threshold]
    results = ranked[:top]
    return {
        "method": method,
        "query_source": "text",
        "threshold": threshold,
        "eligible_count": len(rows),
        "scored_count": sum(row["score"] is not None for row in rows),
        "matched_ids": matched_ids(results, threshold),
        "results": results,
    }


def vector_query_response(search, payload, settings=None, *, exporter=None):
    if not isinstance(payload, dict) or "query" not in payload:
        raise ValueError("Provide a text query in the query field")
    include_candidates = payload.get("include_candidates", False)
    if type(include_candidates) is not bool:
        raise ValueError("include_candidates must be a boolean")
    if include_candidates:
        raise ValueError("include_candidates is not supported by the instance map")

    export = payload.get("export", True)
    if type(export) is not bool:
        raise ValueError("export must be a boolean")
    settings = settings or SearchOptions()
    complete = payload.get("complete_search", settings.complete_search)
    query = {"text": payload["query"], "top": payload.get("top_k", None if complete else 5)}
    for key in ("threshold", "use_templates", "include_absent", "verify_matches", "use_label_vectors", "use_relations",
                "general_search", "complete_search"):
        if key in payload:
            query[key] = payload[key]
    result = search_response(search, query, settings)
    if export and exporter is not None:
        exporter(query["text"], result)
    return result


def _frame_request(body):
    data = msgpack.unpackb(body, raw=False, max_map_len=4, max_array_len=0, max_str_len=2048)
    if not isinstance(data, dict) or set(data) != {"query", "rgb", "height", "width"}:
        raise ValueError("Expected query, rgb, height and width")
    query, rgb = data["query"], data["rgb"]
    height, width = data["height"], data["width"]
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 512:
        raise ValueError("Expected a nonempty query of up to 512 characters")
    if (type(height) is not int or type(width) is not int or not 1 <= min(height, width)
            or max(height, width) > 4096 or not isinstance(rgb, bytes) or len(rgb) != height * width * 3):
        raise ValueError("Invalid RGB dimensions or buffer")
    return np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3), query.strip()


@contextmanager
def serve_api(search, host, port, *, settings=None, vector_query=False, exporter=None, frame_detector=None):
    if settings and settings.complete_search and isinstance(search, SnapshotSearch):
        search.prepare_text()
    route = "/v1/vector_query" if vector_query else "/api/query"
    frame_lock = Lock()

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

        def do_GET(self):
            if vector_query and self.path == "/health":
                self._json(200, {"status": "ok"})
            else:
                self.send_error(501, "Unsupported method ('GET')")

        def do_POST(self):
            frame_request = (vector_query and frame_detector is not None and self.path == "/v1/frame_query")
            if self.path != route and not frame_request:
                self._json(404, {"error": "Unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if frame_request:
                    if self.headers.get_content_type() != "application/msgpack" or not 0 < length <= 8 * 1024**2:
                        raise ValueError("Expected a MessagePack RGB frame of up to 8 MiB")
                    if not frame_lock.acquire(blocking=False):
                        return self._json(429, {"error": "Frame search busy"})
                    try:
                        rgb, text = _frame_request(self.rfile.read(length))
                        response = search.match_frame(frame_detector, rgb, text)
                    finally:
                        frame_lock.release()
                    return self._json(200, response)
                if not 0 < length <= 16384:
                    raise ValueError("Provide a JSON body of up to 16 KiB")
                payload = json.loads(self.rfile.read(length))
                if vector_query:
                    response = vector_query_response(search, payload, settings, exporter=exporter)
                else:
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
            if vector_query:
                raise SystemExit(f"Vector query API port {host}:{port} is already in use.") from None
            raise SystemExit(
                f"Semantic query API port {host}:{port} is already in use. "
                "Choose a different --api-port or omit --api-port to start only the web viewer."
            ) from None
        raise

    with server:
        worker = Thread(target=server.serve_forever, name="semantic-search-api", daemon=True)
        worker.start()
        print(f"Semantic query API: http://{host}:{server.server_port}{route}", flush=True)
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()
