"""L5 HTTP interface for the three L4 searches and anchor patrol."""
from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import logging
import os
from threading import Lock

from .patrol_api import PATROL_PATH, PatrolAPI, unique_fields
from .search_history import SearchCall

_SEARCH_FIELDS = {
    "/v1/visual-search": {"query", "export", "only_views"},
    "/v1/instant-search": {"query", "export", "frame_timeout_s", "mode", "threshold"},
    "/v1/vector-search": {"query", "export", "top_k", "threshold", "use_templates",
                          "include_absent", "include_candidates"},
}
_POST_PATHS = set(_SEARCH_FIELDS) | {PATROL_PATH}
_LOG = logging.getLogger(__name__)


def _arguments(path, data):
    if not isinstance(data, dict) or data.keys() - _SEARCH_FIELDS[path]:
        raise ValueError("Expected a JSON object with supported search parameters")
    query = data.get("query")
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 512:
        raise ValueError("query must contain 1 to 512 characters")
    data["query"] = query.strip()
    data["query"].encode("utf-8")  # Reject unpaired JSON surrogates before dispatch.
    data.setdefault("export", False)
    for key in ("export", "use_templates", "include_absent", "include_candidates"):
        if key in data and type(data[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if data.get("include_candidates"):
        raise ValueError("include_candidates is not supported")
    if path == "/v1/instant-search":
        if data.get("mode", "accurate") not in ("fast", "accurate"):
            raise ValueError("mode must be fast or accurate")
        if "threshold" in data and data.get("mode") != "fast":
            raise ValueError("instant-search threshold is only supported in fast mode")
    if "top_k" in data and (type(data["top_k"]) is not int or not 1 <= data["top_k"] <= 100):
        raise ValueError("top_k must be an integer in [1, 100]")
    if "threshold" in data and (type(data["threshold"]) not in (int, float) or not -1 <= data["threshold"] <= 1):
        raise ValueError("threshold must be a number in [-1, 1]")
    wait = data.get("frame_timeout_s", 2)
    if type(wait) not in (int, float) or not 0 < wait <= 30:
        raise ValueError("frame_timeout_s must be in (0, 30]")
    views = data.get("only_views", [])
    if not isinstance(views, list) or any(
        not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int or i < 0 for i in pair)
        for pair in views
    ):
        raise ValueError("only_views must be an array of nonnegative [station, yaw] integer pairs")
    return data


class SearchHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def _json(self, code, data, call=None):
        if self.path in _POST_PATHS and code != 200:
            data = {**data, "success": False}
        try:
            text = json.dumps(data, ensure_ascii=False, allow_nan=False)
            body = text.encode("utf-8")
        except (TypeError, ValueError, RecursionError):
            _LOG.exception("API result could not be serialized")
            code, data = 500, {"error": "Internal serialization error", "success": False}
            text = json.dumps(data)
            body = text.encode("utf-8")
        if call is not None:
            call.save(code, data.get("success"), text)
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        auth = self.server.authorization
        return not auth or hmac.compare_digest(self.headers.get("Authorization", "").encode("latin1"), auth)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == PATROL_PATH:
            if not self._authorized():
                return self._json(401, {"error": "Bearer token required"})
            self._json(200, self.server.patrol.get())
        elif self.path in _SEARCH_FIELDS:
            self._json(405, {"error": "Use POST for searches"})
        else:
            self._json(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path not in _POST_PATHS:
            return self._json(404, {"error": "Unknown endpoint"})
        call = SearchCall(self.path) if self.path in _SEARCH_FIELDS else None
        code, data = self._post(call)
        self._json(code, data, call)

    def _post(self, call):
        if not self._authorized():
            return 401, {"error": "Bearer token required"}
        if self.headers.get_content_type() != "application/json":
            return 415, {"error": "Expected application/json"}
        if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
            return 400, {"error": "Expected a single Content-Length"}
        try:
            length = int(self.headers["Content-Length"])
            if length > 16384:
                return 413, {"error": "Request exceeds 16 KiB"}
            if length <= 0:
                raise ValueError
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError
            hook = unique_fields if self.path == PATROL_PATH else None
            payload = json.loads(body.decode("utf-8"), object_pairs_hook=hook)
        except (ValueError, RecursionError):
            return 400, {"error": "Expected a UTF-8 JSON body"}
        except TimeoutError:
            return 408, {"error": "Request timed out"}
        if self.path == PATROL_PATH:
            return self.server.patrol.post(payload)
        call.capture(payload, _SEARCH_FIELDS[self.path])
        try:
            args = _arguments(self.path, payload)
        except ValueError as exc:
            return 400, {"error": str(exc)}
        # Never forward arbitrary tool names or Python-only arguments.
        search, lock = self.server.searches[self.path]
        if args.get("mode") == "fast":
            lock = self.server.fast_lock
        if not lock.acquire(blocking=False):
            return 429, {"error": "Search backend busy, retry later"}
        try:
            result = search(**args)
        except (ConnectionError, TimeoutError, FileNotFoundError):
            return 503, {"error": "Search dependency unavailable"}
        except (ValueError, RuntimeError, KeyError):
            _LOG.exception("Search backend failed")
            return 502, {"error": "Search backend failed"}
        except Exception:
            _LOG.exception("Search failed")
            return 500, {"error": "Internal search error"}
        finally:
            lock.release()
        status = result.get("status")
        if status == "busy":
            return 429, {"error": "Search backend busy, retry later"}
        if status == "object_map_offline":
            return 503, {"status": status, "error": "Object map service unavailable"}
        if status == "error":
            return 502, {"status": status, "error": "Search backend failed"}
        code = {"replay_unavailable": 409, "frame_unavailable": 503}.get(status, 200)
        return code, result


def make_server(registry, host, port, *, token=""):
    if not IPv4Address(host).is_loopback and not token:
        raise ValueError("Set FALHV2_API_TOKEN before listening outside loopback")
    if token and (not token.isascii() or not token.isprintable() or " " in token):
        raise ValueError("FALHV2_API_TOKEN must contain printable ASCII without spaces")
    server = ThreadingHTTPServer((host, port), SearchHandler)
    server.authorization = f"Bearer {token}".encode("ascii") if token else None
    server.patrol = PatrolAPI(registry)
    valen = Lock()
    server.fast_lock = Lock()
    server.searches = {
        "/v1/instant-search": (registry.instant_search, valen),
        "/v1/visual-search": (registry.valen_search, valen),
        "/v1/vector-search": (registry.vector_query, Lock()),
    }
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="falhv2 api-serve", description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--host", help="Listen IPv4 address (non-loopback requires FALHV2_API_TOKEN)")
    parser.add_argument("--port", type=int, help="Override L5.http.port")
    args = parser.parse_args(argv)
    from falhv2.capabilities.registry import CapabilityRegistry

    registry = CapabilityRegistry(args.config)
    http = registry.system_config.l5["http"]
    host = args.host or http["host"]
    port = http["port"] if args.port is None else args.port
    try:
        server = make_server(registry, host, port, token=os.environ.get("FALHV2_API_TOKEN", ""))
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))
    with server:
        print(f"Search API: http://{host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
