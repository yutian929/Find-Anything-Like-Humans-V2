"""Query the persistent object maintainer's SigLIP2 endpoint."""

from __future__ import annotations

from http.client import HTTPConnection, HTTPException
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import msgpack

from falhv2.search_artifacts import search_success


def query_frame(config: dict, query: str, rgb) -> dict:
    """Send one lossless RGB image to the local L3 detector. Keep depth and pose in L4."""
    endpoint = urlsplit(config["endpoint"])
    if endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Fast instant-search requires a local HTTP vector endpoint")
    height, width = rgb.shape[:2]
    data = msgpack.packb({"query": query, "height": height, "width": width, "rgb": rgb.tobytes()},
                         use_bin_type=True)
    # Direct loopback connection: never send frames through a proxy or follow redirects.
    conn = HTTPConnection(endpoint.hostname, endpoint.port, timeout=float(config.get("timeout_s", 10)))
    try:
        conn.request("POST", "/v1/frame_query", body=data, headers={"Content-Type": "application/msgpack"})
        response = conn.getresponse()
        if response.status == 429:
            return {"status": "busy", "error": "Frame search busy"}
        if response.status in (404, 503):
            raise ConnectionError("Fast frame search unavailable on the L3 vector service")
        if response.status != 200:
            raise RuntimeError(f"Frame search failed with HTTP {response.status}")
        return json.load(response)
    except (HTTPException, OSError) as exc:
        raise ConnectionError("Fast frame search unavailable on the L3 vector service") from exc
    finally:
        conn.close()


def query_vectors(config: dict, query: str, *, top_k: int | None = None,
                  threshold: float | None = None, use_templates: bool = False,
                  include_absent: bool = False, include_candidates: bool = False, export: bool = True) -> dict:
    endpoint = str(config.get("endpoint", "http://127.0.0.1:18761/v1/vector_query"))
    limit = config.get("default_top_k") if top_k is None else top_k
    payload = {"query": query,
               "threshold": float(config.get("default_threshold", 0.10) if threshold is None else threshold),
               "use_templates": bool(use_templates), "include_absent": bool(include_absent),
               "include_candidates": bool(include_candidates), "export": bool(export)}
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
            result["success"] = search_success("vector", result)
            return result
    except HTTPError as exc:
        return {"status": "error", "success": False, "endpoint": endpoint,
                "error": f"HTTP {exc.code}: {exc.read(300).decode(errors='replace')}"}
    except (URLError, TimeoutError) as exc:
        return {"status": "object_map_offline", "success": False, "endpoint": endpoint,
                "error": f"Object map vector endpoint unreachable ({exc}); start `bash falhv2.sh up`."}
