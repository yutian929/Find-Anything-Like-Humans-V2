"""Small, dependency-free HTTP server for the read-only dual-map console."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from falhv2.capabilities.world_view import WorldView
from falhv2.config import default_config_path


STATIC = Path(__file__).with_name("static")
IMAGE_PATH = re.compile(r"^/api/snapshots/(\d+)/(\d+)/(first|last)/rgb$")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/camera.mjs": ("camera.mjs", "text/javascript; charset=utf-8"),
}


def make_handler(world: WorldView):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, value: dict) -> None:
            self._send(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/world":
                try:
                    self._json(200, world.read())
                except Exception as exc:
                    self._json(503, {"error": str(exc)})
                return
            if path == "/api/pose":
                try:
                    self._json(200, world.read_pose())
                except Exception as exc:
                    self._json(503, {"error": str(exc)})
                return
            if path == "/api/config":
                self._json(200, world.read_config())
                return
            if path == "/api/cloud":
                try:
                    self._json(200, world.read_cloud())
                except Exception as exc:
                    self._json(503, {"error": str(exc), "points": []})
                return
            if path == "/api/health":
                self._json(200, {"status": "ok"})
                return
            match = IMAGE_PATH.fullmatch(path)
            if match:
                image = world.registry.snapshots.snapshot_rgb_path(
                    int(match[1]), int(match[2]), match[3])
                if image is None:
                    self._json(404, {"error": "Snapshot not found"})
                else:
                    try:
                        self._send(200, image.read_bytes(), "image/png")
                    except OSError:
                        self._json(404, {"error": "Snapshot not found"})
                return
            if path in ASSETS:
                filename, content_type = ASSETS[path]
                self._send(200, (STATIC / filename).read_bytes(), content_type)
                return
            self._json(404, {"error": "Not found"})

        def do_POST(self):
            self._json(405, {"error": "This console is read-only"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the read-only FALHv2 dual-map dashboard")
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args(argv)
    world = WorldView(args.config)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(world))
    print(f"FALHv2 dashboard ready at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
