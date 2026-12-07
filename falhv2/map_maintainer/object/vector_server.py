"""Standalone HTTP JSON server inside Fast System exposing SigLIP2 / TextRegion vector search.

Runs HTTP socket handling on a lightweight daemon thread and executes actual GPU text encoding +
cosine ranking synchronously on the Fast System's main pipeline thread via `process_pending()`,
avoiding CUDA multi-thread contention while staying completely decoupled from Valen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
from typing import Any

import numpy as np

from falhv2.map_maintainer.visualization.semantic_query import encode_query
from falhv2.map_maintainer.visualization.semantic_search import rank_instances


@dataclass
class _QueryJob:
    payload: dict[str, Any]
    done: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: str | None = None


class VectorQueryServer:
    def __init__(self, cfg: dict[str, Any]):
        self.enabled = bool(cfg.get("enabled", True))
        self.host = str(cfg.get("host", "127.0.0.1"))
        self.port = int(cfg.get("port", 18761))
        self.default_threshold = float(cfg.get("default_threshold", 0.10))
        self._jobs: queue.Queue[_QueryJob] = queue.Queue(maxsize=16)
        self._stats_lock = threading.Lock()
        self._stats = {"global_count": 0, "candidate_count": 0, "processed_frames": 0}
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._start()

    def _start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep terminal quiet

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    with parent._stats_lock:
                        stats = dict(parent._stats)
                    self._send_json(HTTPStatus.OK, {"status": "ok", **stats})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                if self.path.rstrip("/") != "/v1/vector_query":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                    return

                query_text = str(body.get("query", "")).strip()
                if not query_text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'query' must be a nonempty string"})
                    return

                job = _QueryJob(payload=body)
                try:
                    parent._jobs.put(job, timeout=1.0)
                except queue.Full:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Vector query queue full"})
                    return

                if not job.done.wait(timeout=15.0):
                    self._send_json(HTTPStatus.GATEWAY_TIMEOUT, {"error": "Timed out waiting for GPU pipeline"})
                    return
                if job.error is not None:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": job.error})
                    return
                self._send_json(HTTPStatus.OK, job.result or {})

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="vector-query-http", daemon=True)
        self._thread.start()
        print(f"[vector_query_api] listening on http://{self.host}:{self.port}/v1/vector_query", flush=True)

    def update_stats(self, instance_manager: Any, processed_frames: int) -> None:
        if not self.enabled:
            return
        with self._stats_lock:
            self._stats = {
                "global_count": len(instance_manager.globals),
                "candidate_count": len(instance_manager.candidates),
                "processed_frames": int(processed_frames),
            }

    def process_pending(self, encoder: Any, instance_manager: Any) -> None:
        if not self.enabled or encoder is None:
            return
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            try:
                job.result = self._execute_query(job.payload, encoder, instance_manager)
            except Exception as exc:
                job.error = str(exc)
            finally:
                job.done.set()

    def _execute_query(self, payload: dict[str, Any], encoder: Any, instance_manager: Any) -> dict[str, Any]:
        query_text = str(payload["query"]).strip()
        top_k = max(1, int(payload.get("top_k", 10)))
        threshold = float(payload.get("threshold", self.default_threshold))
        use_templates = bool(payload.get("use_templates", False))
        include_absent = bool(payload.get("include_absent", False))
        include_candidates = bool(payload.get("include_candidates", False))

        text_vec = encode_query(encoder, query_text, use_templates=use_templates)
        globals_snap = instance_manager.semantic_snapshot()
        if not include_absent:
            globals_snap = [g for g in globals_snap if g["state"] != "absent"]

        ranked = rank_instances(globals_snap, text_vec) if globals_snap else []
        by_id = {g["id"]: g for g in globals_snap}

        matches = []
        for gid, score, ref_idx in ranked[:top_k]:
            inst = by_id[gid]
            corners = np.asarray(inst["corners"], dtype=np.float64)
            lower = corners.min(axis=0)
            upper = corners.max(axis=0)
            center = 0.5 * (lower + upper)
            matches.append(
                {
                    "object_id": f"global-{gid}",
                    "global_id": int(gid),
                    "state": str(inst["state"]),
                    "cosine_score": None if score is None else round(float(score), 5),
                    "above_threshold": bool(score is not None and score > threshold),
                    "winning_reference_index": ref_idx,
                    "position": [round(float(v), 4) for v in center],
                    "aabb": {
                        "min": [round(float(v), 4) for v in lower],
                        "max": [round(float(v), 4) for v in upper],
                    },
                }
            )

        candidate_matches = []
        if include_candidates:
            cands_snap = instance_manager.semantic_candidate_snapshot()
            pseudo = [{"id": c["candidate_id"], "features": c["features"], "corners": c["corners"]} for c in cands_snap]
            cand_ranked = rank_instances(pseudo, text_vec) if pseudo else []
            cand_by_id = {c["candidate_id"]: c for c in cands_snap}
            for cid, score, ref_idx in cand_ranked[:top_k]:
                c = cand_by_id[cid]
                corners = np.asarray(c["corners"], dtype=np.float64)
                lower, upper = corners.min(axis=0), corners.max(axis=0)
                center = 0.5 * (lower + upper)
                candidate_matches.append(
                    {
                        "candidate_id": f"candidate-{cid}",
                        "cosine_score": None if score is None else round(float(score), 5),
                        "above_threshold": bool(score is not None and score > threshold),
                        "position": [round(float(v), 4) for v in center],
                        "qualified_support_count": int(c["qualified_support_count"]),
                    }
                )

        return {
            "query": query_text,
            "threshold": threshold,
            "use_templates": use_templates,
            "total_evaluated_globals": len(globals_snap),
            "above_threshold_count": sum(1 for m in matches if m["above_threshold"]),
            "matches": matches,
            "candidates": candidate_matches,
        }

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
