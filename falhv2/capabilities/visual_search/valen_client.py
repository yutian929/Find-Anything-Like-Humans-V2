"""Valen-Decision-1.5 clients:
- HttpValenClient: talks to /v1/decisions server (CUDA server or CPU GGUF server)
- NativeCudaValenClient: loads Valen-Team/Valen-Decision-1.5-0.8B in-process on Jetson Orin CUDA
  using `attn_implementation="eager"` and offline HuggingFace cache.
"""
from __future__ import annotations

import base64
import json
import math
import os
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2

from falhv2.paths import resolve_model_path


def _bounded(value: Any, maximum: float = 1.0) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= value <= maximum:
        raise ValueError(f"Valen returned an invalid numeric answer: {value!r}")
    return float(value)


class _BaseValenMixin:
    model: str

    def decisions(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError

    def _build_payload(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("Could not JPEG-encode image for Valen")
        image_url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
        message = {"role": "user", "content": [{"type": "input_image", "image_url": image_url}]}
        return {"model": self.model, "input": [message], "questions": questions}

    @staticmethod
    def _parse_answers(body: dict[str, Any], questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers = {a["name"]: a for a in body["answers"]}
        for q in questions:
            if answers.get(q["name"], {}).get("type") != q["type"]:
                raise ValueError(f"Missing or mismatched Valen answer for {q['name']!r}")
        return answers

    def inspect(self, image_bgr, target: str) -> dict[str, Any]:
        levels = [
            {"label": str(i), "description": desc}
            for i, desc in enumerate(["Absent or unrecognizable", "Partially visible", "Clearly recognizable"])
        ]
        questions = [
            {
                "name": "present",
                "type": "predicate",
                "instructions": f"Search request: {target}\nThe requested object is visible in the image.",
            },
            {
                "name": "visibility",
                "type": "score",
                "levels": levels,
                "instructions": f"Search request: {target}\nHow clearly is the requested object visible?",
            },
            {
                "name": "region",
                "type": "bbox",
                "image": 0,
                "instructions": f"Locate the object described in this request: {target}",
            },
        ]
        a = self.decisions(image_bgr, questions)
        box = [_bounded(n) for n in a["region"]["bbox"]]
        if len(box) != 4 or box[0] > box[2] or box[1] > box[3]:
            raise ValueError("Valen returned malformed xyxy bounds")
        return {
            "present": _bounded(a["present"]["probability"]),
            "visibility": _bounded(a["visibility"]["score"], 2.0),
            "bbox": box,
            "bbox_confidence": _bounded(a["region"]["confidence"]),
        }

    def verify(self, crop_bgr, target: str) -> str:
        choices = [
            {"value": "match", "description": "The requested object is clearly visible."},
            {"value": "other", "description": "It shows something else."},
            {"value": "uncertain", "description": "Too ambiguous to identify."},
        ]
        questions = [
            {
                "name": "identity",
                "type": "choice",
                "choices": choices,
                "instructions": f"Search request: {target}\nWhich answer describes this crop?",
            }
        ]
        ans = self.decisions(crop_bgr, questions)["identity"]
        choice = ans["choice"]
        if choice not in {"match", "other", "uncertain"}:
            raise ValueError(f"Unknown Valen choice: {choice!r}")
        return str(choice)


class HttpValenClient(_BaseValenMixin):
    def __init__(self, endpoint: str, model: str = "valen-0.8b", timeout: float = 120.0):
        self.endpoint = endpoint
        self.model = model
        self.timeout = float(timeout)

    def is_healthy(self, timeout: float = 1.5) -> bool:
        base = self.endpoint.split("/v1/")[0].rstrip("/") + "/health"
        try:
            with urlopen(base, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def decisions(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        payload = self._build_payload(bgr, questions)
        req = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=self.timeout) as response:
                body = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Valen HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc
        except (URLError, TimeoutError) as exc:
            raise ConnectionError(f"Valen server unavailable at {self.endpoint}: {exc}") from exc
        return self._parse_answers(body, questions)


class NativeCudaValenClient(_BaseValenMixin):
    """In-process CUDA Valen-Decision-1.5 engine (validated on RealMan Orin)."""

    _singleton_lock = threading.Lock()
    _cached_engines: dict[tuple[str, str], "NativeCudaValenClient"] = {}

    def __init__(
        self,
        hf_model_id: str = "Valen-Team/Valen-Decision-1.5-0.8B",
        hf_home: str = "huggingface",
        device: str = "cuda",
    ):
        self.hf_model_id = hf_model_id
        self.model = hf_model_id
        self._lock = threading.Lock()
        if hf_home:
            os.environ.setdefault("HF_HOME", hf_home)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from transformers import AutoModel

        target_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self._engine = (
            AutoModel.from_pretrained(
                hf_model_id,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype="auto",
                attn_implementation="eager",
            )
            .to(target_device)
            .eval()
        )
        self.device = target_device

    @classmethod
    def get_shared(
        cls,
        hf_model_id: str = "Valen-Team/Valen-Decision-1.5-0.8B",
        hf_home: str = "huggingface",
        device: str = "cuda",
    ) -> "NativeCudaValenClient":
        key = (hf_model_id, device)
        with cls._singleton_lock:
            if key not in cls._cached_engines:
                cls._cached_engines[key] = cls(hf_model_id=hf_model_id, hf_home=hf_home, device=device)
            return cls._cached_engines[key]

    def predict_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._engine.predict(payload)

    def decisions(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        payload = self._build_payload(bgr, questions)
        body = self.predict_raw(payload)
        return self._parse_answers(body, questions)


def build_valen_client(valen_cfg: dict[str, Any], *, models_dir: str | None = None):
    """Connect to running Valen HTTP server if reachable, else optionally fall back to native CUDA."""
    endpoint = str(valen_cfg.get("endpoint", "http://127.0.0.1:18765/v1/decisions"))
    alias = str(valen_cfg.get("model_alias", "valen-0.8b"))
    timeout = float(valen_cfg.get("timeout_s", 120.0))
    http_client = HttpValenClient(endpoint=endpoint, model=alias, timeout=timeout)
    if http_client.is_healthy():
        return http_client
    if not bool(valen_cfg.get("auto_cuda_fallback", True)):
        return http_client

    # Probe once with a tiny TCP check before loading 1.6GB weights in-process
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(endpoint)
    if parsed.hostname and parsed.port:
        try:
            with socket.create_connection((parsed.hostname, parsed.port), timeout=0.5):
                return http_client
        except OSError:
            pass

    return NativeCudaValenClient.get_shared(
        hf_model_id=str(valen_cfg.get("hf_model_id", "Valen-Team/Valen-Decision-1.5-0.8B")),
        hf_home=resolve_model_path(str(valen_cfg.get("hf_home", "huggingface")), models_dir=models_dir),
    )
