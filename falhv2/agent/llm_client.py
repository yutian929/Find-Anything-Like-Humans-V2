"""Zero-dependency OpenAI/DeepSeek-compatible LLM & multimodal VLM client for L5 Agent."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from falhv2.paths import SOURCE_ROOT


_DEEPSEEK_FLASH_ALIASES = frozenset({
    "deepseek-v4.1-flash-1214",
    "deepseek-v4.1-flash",
    "deepseek-flash",
})


def _read_dotenv(dotenv_path: Path | None = None) -> dict[str, str]:
    path = dotenv_path or (SOURCE_ROOT / ".env")
    if not path.is_file():
        return {}
    entries: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                entries[key] = val
    except OSError:
        return {}
    return entries


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


class OpenAICompatibleClient:
    """Lightweight HTTP client supporting DeepSeek-V4.1-Flash-1214 (`deepseek-flash`) text & vision."""

    def __init__(self, cfg: dict[str, Any] | None = None, *, dotenv_path: Path | None = None):
        cfg = dict(cfg or {})
        dotenv = _read_dotenv(dotenv_path)

        def _env(name: str) -> str:
            return (os.environ.get(name) or dotenv.get(name) or "").strip()

        self.enabled = bool(cfg.get("enabled", True))
        self.base_url = str(
            _env("FALHV2_LLM_BASE_URL")
            or _env("DEEPSEEK_BASE_URL")
            or _env("OPENAI_BASE_URL")
            or cfg.get("base_url")
            or "https://api.deepseek.com/v1"
        ).rstrip("/")
        self.api_key = str(
            _env("FALHV2_LLM_API_KEY")
            or _env("DEEPSEEK_API_KEY")
            or _env("OPENAI_API_KEY")
            or cfg.get("api_key")
            or ""
        ).strip()
        self.model = str(
            _env("FALHV2_LLM_MODEL")
            or _env("DEEPSEEK_MODEL")
            or cfg.get("model")
            or "deepseek-flash"
        ).strip()
        self.vision = bool(cfg.get("vision", True))
        self.timeout_s = float(cfg.get("timeout_s", 20.0))

    @property
    def effective_model(self) -> str:
        """Map DeepSeek-V4.1-Flash-1214 checkpoint names to `deepseek-flash` on official api.deepseek.com."""
        host = (urlparse(self.base_url).hostname or "").lower()
        if host == "api.deepseek.com" and self.model.lower() in _DEEPSEEK_FLASH_ALIASES:
            return "deepseek-flash"
        return self.model

    @property
    def is_configured(self) -> bool:
        if not self.enabled or not self.model:
            return False
        if self.api_key:
            return True
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in ("127.0.0.1", "localhost") and bool(
            os.environ.get("FALHV2_LLM_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL")
        )

    def status_summary(self) -> dict[str, Any]:
        return {
            "configured": self.is_configured,
            "base_url": self.base_url,
            "model": self.effective_model,
            "configured_model": self.model,
            "vision": self.vision,
        }

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
        with urlopen(req, timeout=self.timeout_s) as resp:
            return json.load(resp)

    def chat_json(self, messages: list[dict[str, Any]], *, max_tokens: int = 400) -> dict[str, Any] | None:
        if not self.is_configured:
            return None
        base_payload: dict[str, Any] = {
            "model": self.effective_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        try:
            body = self._post_chat({**base_payload, "response_format": {"type": "json_object"}})
        except HTTPError as exc:
            if exc.code == 400:
                try:
                    body = self._post_chat(base_payload)
                except (HTTPError, URLError, TimeoutError, ValueError, OSError):
                    return None
            else:
                return None
        except (URLError, TimeoutError, ValueError, OSError):
            return None

        try:
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return _extract_json_object(str(content))
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    def extract_intent(self, instruction: str) -> dict[str, Any] | None:
        prompt = (
            "你是室内服务机器人的寻物指令解析器。请从用户自然语言中提取目标物体，严格只输出一个JSON对象："
            '{"target": "核心目标物体描述(如瓶装牛奶)", "search_terms": ["核心词", "同义或简短词"], '
            '"carrier_priors": ["可能放置的家具/容器(若用户提到或强相关，最多2个，否则空数组)"], '
            '"recall_only": false}。只有当用户明确只询问过去记忆而不需要找当前位置时 recall_only 才为 true。'
        )
        return self.chat_json(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": instruction},
            ],
            max_tokens=220,
        )

    def inspect_image(
        self,
        image_data_url: str,
        target: str,
        visible_objects: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if not self.is_configured or not self.vision or not image_data_url:
            return None
        vis_summary = [
            {"object_id": item["object_id"], "bbox_norm": item.get("bbox_norm")}
            for item in (visible_objects or [])[:16]
        ]
        prompt = (
            f"请仔细观察当前机器人相机画面，寻找目标物体：「{target}」。"
            f"画面中绿框标注了已知3D物体编号: {json.dumps(vis_summary, ensure_ascii=False)}。"
            "如果确认看到目标，返回 found=true，并给出最匹配的 object_id（若无匹配绿框则为 null）"
            "以及目标紧致归一化包围盒 bbox_norm=[x0, y0, x1, y1]（范围0到1）。"
            "如果没看到或被遮挡需要微调视角，返回 found=false，并在 suggested_step 中可选建议 "
            "'turn_left' | 'turn_right' | 'forward' | null。"
            '严格只输出JSON: {"found": bool, "confidence": float, "object_id": int|null, '
            '"bbox_norm": [x0,y0,x1,y1]|null, "suggested_step": str|null, "reason": "简短说明"}'
        )
        return self.chat_json(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
            max_tokens=300,
        )
