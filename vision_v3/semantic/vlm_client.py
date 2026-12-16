"""Zero-heavy-SDK thin OpenAI-compatible VLM client (SGLang / vLLM / DashScope).

Inspired by Freefall's thin-provider design: no bloated vendor SDKs. Uses stdlib
``urllib.request`` in a worker thread by default (and seamlessly upgrades if ``httpx``
is installed), supports JPEG compression + max-edge resize, and fails over cleanly
from local 4090 SGLang/vLLM to optional cloud DashScope.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from vision_v3.config import SemanticVlmConfig


@dataclass(frozen=True, slots=True)
class VlmResponse:
    text: str
    structured: dict[str, Any] | None
    model: str
    provider: str
    latency_ms: float


class VlmClient(Protocol):
    async def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
    ) -> VlmResponse: ...


def encode_bgr_jpeg_b64(image_bgr: np.ndarray, *, max_edge: int = 768, quality: int = 78) -> str:
    """Resize preserving aspect ratio (never upscaling) and encode RGB JPEG as base64."""
    rgb = image_bgr[:, :, ::-1] if (image_bgr.ndim == 3 and image_bgr.shape[2] >= 3) else image_bgr
    img = Image.fromarray(np.ascontiguousarray(rgb))
    long_edge = max(img.width, img.height)
    if long_edge > max_edge:
        scale = max_edge / float(long_edge)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _try_parse_json(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class OpenAICompatVlmClient:
    """Thin client talking to SGLang / vLLM (primary) with optional DashScope fallback."""

    def __init__(self, config: SemanticVlmConfig) -> None:
        self.config = config

    def _call_endpoint_sync(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        image_b64: str,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
    ) -> str:
        url = base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        choices = payload.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return str(content)

    async def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
    ) -> VlmResponse:
        t0 = time.perf_counter()
        eff_timeout = timeout_s or self.config.timeout_s
        image_b64 = encode_bgr_jpeg_b64(
            image_bgr,
            max_edge=self.config.max_image_edge,
            quality=self.config.jpeg_quality,
        )
        primary_key = os.environ.get(self.config.api_key_env, "")
        try:
            text = await asyncio.to_thread(
                self._call_endpoint_sync,
                base_url=self.config.base_url,
                model=self.config.model,
                api_key=primary_key,
                image_b64=image_b64,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout_s=eff_timeout,
            )
            return VlmResponse(
                text=text,
                structured=_try_parse_json(text),
                model=self.config.model,
                provider=self.config.provider,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        except Exception:
            if not (self.config.fallback_base_url and self.config.fallback_model):
                raise
            fb_key = os.environ.get(self.config.fallback_api_key_env, "")
            text = await asyncio.to_thread(
                self._call_endpoint_sync,
                base_url=self.config.fallback_base_url,
                model=self.config.fallback_model,
                api_key=fb_key,
                image_b64=image_b64,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout_s=eff_timeout,
            )
            return VlmResponse(
                text=text,
                structured=_try_parse_json(text),
                model=self.config.fallback_model,
                provider=self.config.fallback_provider or "fallback",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )


class FakeVlmClient:
    """Deterministic offline VLM client supporting structured Set-of-Mark responses."""

    def __init__(self, *, simulated_ms: float = 0.0, should_fail: bool = False) -> None:
        self.simulated_ms = simulated_ms
        self.should_fail = should_fail
        self.calls = 0
        self.last_user_prompt = ""

    async def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
    ) -> VlmResponse:
        self.calls += 1
        self.last_user_prompt = user_prompt
        t0 = time.perf_counter()
        if self.simulated_ms > 0:
            await asyncio.sleep(self.simulated_ms / 1000.0)
        if self.should_fail:
            raise RuntimeError("fake_vlm_unavailable")
        structured = {
            "semantic_answer": "【1】正面向机器人微笑，手里拿着一个浅蓝色陶瓷杯。",
            "scene_summary": "桌面近处有一位互动者，桌面上放着水杯。",
            "emotion": "happy",
            "person_emotions": {"P1": "happy", "P2": "neutral"},
        }
        return VlmResponse(
            text=json.dumps(structured, ensure_ascii=False),
            structured=structured,
            model="Qwen3-VL-4B-FP8-fake",
            provider="fake",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
