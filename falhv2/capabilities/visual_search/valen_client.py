"""Valen-Decision-1.5 clients:
- HttpValenClient: talks to /v1/decisions server (CUDA server or CPU GGUF server)
- NativeCudaValenClient: loads Valen-Decision-1.5 in-process on Jetson Orin CUDA
  using `attn_implementation="eager"` and offline HuggingFace cache.
"""
from __future__ import annotations

import base64
import importlib
import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2

from falhv2.paths import resolve_model_path


DEFAULT_MODEL_ID = "Valen-Team/Valen-Decision-1.5-4B"
DEFAULT_MODEL_ALIAS = "valen-4b"


def _offline_model_source(model_id: str, cache_dir: str) -> str:
    """An offline snapshot copied by revision can lack the Hub's refs/main pointer."""
    if model_id != DEFAULT_MODEL_ID or Path(model_id).is_dir():
        return model_id
    repo = Path(cache_dir) / ("models--" + model_id.replace("/", "--"))
    if (repo / "refs" / "main").is_file():
        return model_id
    configs = list((repo / "snapshots").glob("*/config.json"))
    return str(configs[0].parent) if len(configs) == 1 else model_id


def _bounded(value: Any, maximum: float = 1.0) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= value <= maximum:
        raise ValueError(f"Valen returned an invalid numeric answer: {value!r}")
    return float(value)


class _BaseValenMixin:
    model: str

    def decisions(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError

    def decisions_batch(self, jobs: list[tuple[Any, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
        return [self.decisions(image, questions) for image, questions in jobs]

    @staticmethod
    def _image_part(bgr) -> dict[str, str]:
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("Could not JPEG-encode image for Valen")
        image_url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
        return {"type": "input_image", "image_url": image_url}

    def _build_payload(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        # A tuple is one multi-image request. The outer batch contains independent requests.
        images = bgr if isinstance(bgr, tuple) else (bgr,)
        message = {"role": "user", "content": [self._image_part(image) for image in images]}
        return {"model": self.model, "input": [message], "questions": questions}

    @staticmethod
    def _parse_answers(body: dict[str, Any], questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers = {a["name"]: a for a in body["answers"]}
        for q in questions:
            if answers.get(q["name"], {}).get("type") != q["type"]:
                raise ValueError(f"Missing or mismatched Valen answer for {q['name']!r}")
        return answers

    @staticmethod
    def _region_question(target: str) -> dict[str, Any]:
        return {
            "name": "region",
            "type": "bbox",
            "image": 0,
            "instructions": f"Locate the object described in this request: {target}",
        }

    @staticmethod
    def _region_answer(a: dict[str, Any]) -> dict[str, Any]:
        box = [_bounded(n) for n in a["region"]["bbox"]]
        if len(box) != 4 or box[0] > box[2] or box[1] > box[3]:
            raise ValueError("Valen returned malformed xyxy bounds")
        return {"bbox": box, "bbox_confidence": _bounded(a["region"]["confidence"])}

    @staticmethod
    def _presence_prompt(target: str) -> str:
        return f"图中有「{target}」。"

    def _predicate_batch(self, inputs: list[Any], name: str, instructions: str) -> list[float]:
        questions = [{"name": name, "type": "predicate", "instructions": instructions}]
        jobs = [(images, questions) for images in inputs]
        return [_bounded(a[name]["probability"]) for a in self.decisions_batch(jobs)]

    def presence_batch(self, images_bgr: list[Any], target: str) -> list[float]:
        return self._predicate_batch(images_bgr, "present", self._presence_prompt(target))

    def presence_and_locate(self, image_bgr: Any, target: str) -> dict[str, Any]:
        answer, = self.presence_and_locate_batch([image_bgr], target)
        return answer

    def presence_and_locate_batch(self, images_bgr: list[Any], target: str) -> list[dict[str, Any]]:
        """Share one image between both questions, with an independent state per frame."""
        questions = [
            {"name": "present", "type": "predicate", "instructions": self._presence_prompt(target)},
            self._region_question(target),
        ]
        jobs = [(image, questions) for image in images_bgr]
        rows = []
        for answers in self.decisions_batch(jobs):
            probability = _bounded(answers["present"]["probability"])
            if answers["region"].get("bbox") in (None, []):
                region = {"bbox": None, "bbox_confidence": None}
            else:
                region = self._region_answer(answers)
            rows.append({"image_present": probability, **region})
        return rows

    def locate_batch(self, images_bgr: list[Any], target: str) -> list[dict[str, Any]]:
        questions = [self._region_question(target)]
        jobs = [(image, questions) for image in images_bgr]
        return [self._region_answer(a) for a in self.decisions_batch(jobs)]

    def verify_pairs_batch(self, pairs: list[tuple[Any, Any]], target: str) -> list[float]:
        return self._predicate_batch(
            pairs, "identity",
            f"第一张图用彩虹框标出候选区域，第二张图是该区域的原图裁剪。框内的物体是「{target}」。",
        )

    @classmethod
    def _inspect_questions(cls, target: str) -> list[dict[str, Any]]:
        levels = [
            {"label": str(i), "description": desc}
            for i, desc in enumerate(["Absent or unrecognizable", "Partially visible", "Clearly recognizable"])
        ]
        return [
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
            cls._region_question(target),
        ]

    @classmethod
    def _inspect_answer(cls, a: dict[str, Any]) -> dict[str, Any]:
        return {
            "present": _bounded(a["present"]["probability"]),
            "visibility": _bounded(a["visibility"]["score"], 2.0),
            **cls._region_answer(a),
        }

    def inspect(self, image_bgr, target: str) -> dict[str, Any]:
        questions = self._inspect_questions(target)
        return self._inspect_answer(self.decisions(image_bgr, questions))

    def inspect_batch(self, images_bgr: list[Any], target: str) -> list[dict[str, Any]]:
        questions = self._inspect_questions(target)
        jobs = [(image, questions) for image in images_bgr]
        return [self._inspect_answer(a) for a in self.decisions_batch(jobs)]

    @staticmethod
    def _verify_questions(target: str) -> list[dict[str, Any]]:
        choices = [
            {"value": "match", "description": "The requested object is clearly visible."},
            {"value": "other", "description": "It shows something else."},
            {"value": "uncertain", "description": "Too ambiguous to identify."},
        ]
        return [
            {
                "name": "identity",
                "type": "choice",
                "choices": choices,
                "instructions": f"Search request: {target}\nWhich answer describes this crop?",
            }
        ]
    @staticmethod
    def _verify_answer(answers: dict[str, Any]) -> str:
        ans = answers["identity"]
        choice = ans["choice"]
        if choice not in {"match", "other", "uncertain"}:
            raise ValueError(f"Unknown Valen choice: {choice!r}")
        return str(choice)

    def verify(self, crop_bgr, target: str) -> str:
        questions = self._verify_questions(target)
        return self._verify_answer(self.decisions(crop_bgr, questions))

    def verify_batch(self, crops_bgr: list[Any], target: str) -> list[str]:
        questions = self._verify_questions(target)
        jobs = [(crop, questions) for crop in crops_bgr]
        return [self._verify_answer(a) for a in self.decisions_batch(jobs)]


class HttpValenClient(_BaseValenMixin):
    def __init__(self, endpoint: str, model: str = DEFAULT_MODEL_ALIAS, timeout: float = 120.0):
        self.endpoint = endpoint
        self.model = model
        self.timeout = float(timeout)
        self._batch_available = True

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

    def decisions_batch(self, jobs: list[tuple[Any, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
        if not jobs:
            return []
        if not self._batch_available:
            return super().decisions_batch(jobs)
        payloads = [self._build_payload(image, questions) for image, questions in jobs]
        endpoint = self.endpoint.rstrip("/") + "/batch"
        req = Request(endpoint, data=json.dumps({"requests": payloads}).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=self.timeout) as response:
                body = json.load(response)
        except HTTPError as exc:
            if exc.code == 404:
                self._batch_available = False
                logging.warning("Valen server has no batch endpoint; using individual requests at %s", self.endpoint)
                return super().decisions_batch(jobs)
            raise RuntimeError(f"Valen batch HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc
        except (URLError, TimeoutError) as exc:
            raise ConnectionError(f"Valen batch server unavailable at {endpoint}: {exc}") from exc
        responses = body.get("responses")
        if not isinstance(responses, list) or len(responses) != len(jobs):
            raise ValueError("Valen batch response count differs from request count")
        return [self._parse_answers(result, questions)
                for result, (_, questions) in zip(responses, jobs)]


class NativeCudaValenClient(_BaseValenMixin):
    """In-process CUDA Valen-Decision-1.5 engine (validated on RealMan Orin)."""

    _singleton_lock = threading.Lock()
    _cached_engines: dict[tuple[str, str], "NativeCudaValenClient"] = {}

    def __init__(
        self,
        hf_model_id: str = DEFAULT_MODEL_ID,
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
        from huggingface_hub.constants import HF_HUB_CACHE
        from transformers import AutoModel

        target_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self._engine = (
            AutoModel.from_pretrained(
                _offline_model_source(hf_model_id, HF_HUB_CACHE),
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
        hf_model_id: str = DEFAULT_MODEL_ID,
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

    def predict_batch_raw(self, payloads: list[dict[str, Any]], *, max_tokens: int = 32768) -> list[dict[str, Any]]:
        """Batch independent Decisions states in one native model forward when they fit."""
        if not payloads:
            return []
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        import torch

        module = importlib.import_module(self._engine.__class__.__module__)
        with self._lock, torch.inference_mode():
            self._engine.eval()
            states = []
            for payload in payloads:
                if not isinstance(payload, dict) or "input" not in payload:
                    raise ValueError("Batch entries must be public Decisions requests")
                internal = module.to_internal(payload, allow_video=True)
                compiler = self._engine.make_compiler(execution="shared_state")
                with module.local_images(internal) as prepared:
                    state = compiler.compile({"request": prepared})
                states.append(state)
            logits_by_state = self._engine.forward_state_batch(states, max_tokens=max_tokens)
            if len(logits_by_state) != len(states):
                raise ValueError("Valen batch returned the wrong number of states")
            responses = []
            for payload, state, logits in zip(payloads, states, logits_by_state):
                if len(logits) != len(state.questions):
                    raise ValueError("Valen batch returned the wrong number of question answers")
                temperature = payload.get("temperature", 1.0)
                answers = {q.qid: module.answer(q, z, temperature) for q, z in zip(state.questions, logits)}
                response = {
                    "model": self._engine.model_name,
                    "answers": answers,
                    "usage": {"input_tokens": state.logical_tokens, "output_tokens": 0},
                    "internal_usage": {"compute_tokens": state.compute_tokens},
                }
                responses.append(module.to_public(payload, response))
            return responses

    def decisions(self, bgr, questions: list[dict[str, Any]]) -> dict[str, Any]:
        payload = self._build_payload(bgr, questions)
        body = self.predict_raw(payload)
        return self._parse_answers(body, questions)

    def decisions_batch(self, jobs: list[tuple[Any, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
        if not jobs:
            return []
        payloads = [self._build_payload(image, questions) for image, questions in jobs]
        responses = self.predict_batch_raw(payloads)
        if len(responses) != len(jobs):
            raise ValueError("Valen batch response count differs from request count")
        return [self._parse_answers(response, questions)
                for response, (_, questions) in zip(responses, jobs)]


def build_valen_client(valen_cfg: dict[str, Any], *, models_dir: str | None = None):
    """Connect to running Valen HTTP server if reachable, else optionally fall back to native CUDA."""
    endpoint = str(valen_cfg.get("endpoint", "http://127.0.0.1:18765/v1/decisions"))
    alias = str(valen_cfg.get("model_alias", DEFAULT_MODEL_ALIAS))
    timeout = float(valen_cfg.get("timeout_s", 120.0))
    http_client = HttpValenClient(endpoint=endpoint, model=alias, timeout=timeout)
    if http_client.is_healthy():
        return http_client
    if not bool(valen_cfg.get("auto_cuda_fallback", True)):
        return http_client

    # Probe once with a tiny TCP check before loading model weights in-process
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
        hf_model_id=str(valen_cfg.get("hf_model_id", DEFAULT_MODEL_ID)),
        hf_home=resolve_model_path(str(valen_cfg.get("hf_home", "huggingface")), models_dir=models_dir),
    )
