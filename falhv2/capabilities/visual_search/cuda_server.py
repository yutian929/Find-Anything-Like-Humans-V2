#!/usr/bin/env python3
"""Persistent Native CUDA HTTP Server for Valen-Decision-1.5 (/v1/decisions + /health)."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import signal
from typing import Any

from .valen_client import NativeCudaValenClient


def serve_valen_cuda(
    host: str = "127.0.0.1",
    port: int = 18765,
    hf_model_id: str = "Valen-Team/Valen-Decision-1.5-0.8B",
    hf_home: str = "huggingface",
    device: str = "cuda",
    batch_size: int = 4,
    batch_max_tokens: int = 32768,
) -> int:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(batch_max_tokens) is not int or batch_max_tokens < 1:
        raise ValueError("batch_max_tokens must be a positive integer")
    print(f"[valen_cuda_server] loading {hf_model_id} on {device} ...", flush=True)
    engine = NativeCudaValenClient.get_shared(hf_model_id=hf_model_id, hf_home=hf_home, device=device)
    print(f"[valen_cuda_server] ready on http://{host}:{port}/v1/decisions (device={engine.device})", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "model": hf_model_id, "device": engine.device})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            route = self.path.rstrip("/")
            if route not in {"/v1/decisions", "/v1/decisions/batch"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if route == "/v1/decisions/batch":
                    requests = payload.get("requests") if isinstance(payload, dict) else None
                    if not isinstance(requests, list) or not 1 <= len(requests) <= batch_size:
                        raise ValueError(f"Batch must contain 1–{batch_size} requests")
                    response = {"responses": engine.predict_batch_raw(requests, max_tokens=batch_max_tokens)}
                else:
                    response = engine.predict_raw(payload)
                self._send_json(HTTPStatus.OK, response)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    httpd = ThreadingHTTPServer((host, int(port)), Handler)

    def _stop(_sig, _frm):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    import threading
    signal.signal(signal.SIGTERM, _stop)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--model-id", default="Valen-Team/Valen-Decision-1.5-0.8B")
    parser.add_argument("--hf-home", default="huggingface")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-max-tokens", type=int, default=32768)
    args = parser.parse_args(argv)
    return serve_valen_cuda(
        host=args.host,
        port=args.port,
        hf_model_id=args.model_id,
        hf_home=args.hf_home,
        device=args.device,
        batch_size=args.batch_size,
        batch_max_tokens=args.batch_max_tokens,
    )


if __name__ == "__main__":
    raise SystemExit(main())
