"""Query the persistent object maintainer's SigLIP2 endpoint."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def query_vectors(config: dict, query: str, *, top_k: int | None = None,
                  threshold: float | None = None, use_templates: bool = False,
                  include_absent: bool = False, include_candidates: bool = False, export: bool = True) -> dict:
    endpoint = str(config.get("endpoint", "http://127.0.0.1:18761/v1/vector_query"))
    limit = config.get("default_top_k") if top_k is None else top_k
    payload = {"query": query,
               "use_templates": bool(use_templates), "include_absent": bool(include_absent),
               "include_candidates": bool(include_candidates), "export": bool(export)}
    if threshold is None:
        payload["text_threshold"] = float(config.get("default_threshold", 0.10))
    else:
        payload["threshold"] = float(threshold)
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("top_k must be a positive integer")
        payload["top_k"] = limit
    request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=float(config.get("timeout_s", 10.0))) as response:
            result = json.load(response)
            result["status"] = "ok"
            return result
    except HTTPError as exc:
        return {"status": "error", "endpoint": endpoint,
                "error": f"HTTP {exc.code}: {exc.read(300).decode(errors='replace')}"}
    except (URLError, TimeoutError) as exc:
        return {"status": "object_map_offline", "endpoint": endpoint,
                "error": f"Object map vector endpoint unreachable ({exc}); start `bash falhv2.sh up`."}
