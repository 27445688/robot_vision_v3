"""Zero-heavy-SDK thin OpenAI-compatible VLM client (llama.cpp / SGLang / vLLM / DashScope).

Upgraded for high-concurrency RTX 5090 Qwen4 serving:
- Persistent ``httpx.AsyncClient`` connection pool with ``asyncio.Semaphore`` backpressure
  (automatic stdlib ``urllib.request`` zero-dependency fallback).
- Loopback proxy bypass so Windows/Linux HTTP proxies never intercept local ``127.0.0.1`` calls.
- Explicit thinking-chain suppression (``chat_template_kwargs={"enable_thinking": false}``),
  configurable ``extra_body``, optional JSON ``response_format``, and native OpenAI SSE streaming
  with accurate TTFT measurement.
- Startup ``health_check()`` preflight so cold-start readiness is verified before first traffic.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from vision_v3.config import SemanticVlmConfig

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency fallback
    httpx = None  # type: ignore[assignment]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True, slots=True)
class VlmResponse:
    text: str
    structured: dict[str, Any] | None
    model: str
    provider: str
    latency_ms: float
    ttft_ms: float | None = None


class VlmClient(Protocol):
    async def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
        closeups_bgr: Sequence[np.ndarray] = (),
    ) -> VlmResponse: ...


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


CLOSEUP_EDGE = 336  # pixels. The model sees patches of a fixed size, so a small face has to be enlarged


def encode_bgr_jpeg_b64(image_bgr: np.ndarray, *, max_edge: int = 768, min_edge: int = 0, quality: int = 78) -> str:
    """Resize preserving aspect ratio (enlarging only up to ``min_edge``) and encode RGB JPEG as base64."""
    rgb = image_bgr[:, :, ::-1] if (image_bgr.ndim == 3 and image_bgr.shape[2] >= 3) else image_bgr
    img = Image.fromarray(np.ascontiguousarray(rgb))
    long_edge = max(img.width, img.height)
    if long_edge > max_edge or long_edge < min_edge:
        scale = min(max(long_edge, min_edge), max_edge) / float(long_edge)
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.BILINEAR if scale < 1.0 else Image.Resampling.BICUBIC,
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _try_parse_json(text: str) -> dict[str, Any] | None:
    raw = _THINK_BLOCK_RE.sub("", text or "").strip()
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


def _extract_choice_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content", "")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def _parse_sse_delta_content(line: str) -> str | None:
    """Extract incremental delta text from a single OpenAI SSE ``data:`` line."""
    if not line or not line.startswith("data:"):
        return None
    data_str = line[5:].strip()
    if not data_str or data_str == "[DONE]":
        return None
    try:
        event = json.loads(data_str)
    except json.JSONDecodeError:
        return None
    choices = event.get("choices") or []
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    piece = delta.get("content")
    return str(piece) if piece else None


class OpenAICompatVlmClient:
    """High-concurrency thin client for llama.cpp / SGLang / vLLM with optional cloud fallback."""

    def __init__(self, config: SemanticVlmConfig) -> None:
        self.config = config
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._primary_client: Any = None
        self._fallback_client: Any = None

    def _ensure_async_primitives(self) -> tuple[asyncio.Semaphore, Any, Any]:
        loop = asyncio.get_running_loop()
        if self._bound_loop is not loop:
            # Event loop changed (e.g. multiple asyncio.run() calls in tests/CLI): rebind safely.
            self._bound_loop = loop
            self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
            self._primary_client = None
            self._fallback_client = None

        assert self._semaphore is not None
        if self.config.use_httpx and httpx is not None:
            limits = httpx.Limits(
                max_connections=max(16, self.config.max_concurrency * 2),
                max_keepalive_connections=max(8, self.config.max_concurrency),
                keepalive_expiry=60.0,
            )
            if self._primary_client is None:
                self._primary_client = httpx.AsyncClient(
                    limits=limits,
                    trust_env=not _is_loopback_url(self.config.base_url),
                )
            if self.config.fallback_base_url and self._fallback_client is None:
                self._fallback_client = httpx.AsyncClient(
                    limits=limits,
                    trust_env=not _is_loopback_url(self.config.fallback_base_url),
                )
        return self._semaphore, self._primary_client, self._fallback_client

    async def aclose(self) -> None:
        """Close pooled httpx.AsyncClient connections cleanly."""
        for attr in ("_primary_client", "_fallback_client"):
            client = getattr(self, attr)
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _build_payload(
        self,
        *,
        model: str,
        images_b64: list[str],
        system_prompt: str,
        user_prompt: str,
        stream: bool,
        include_engine_controls: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": stream,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        *(
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}}
                            for image in images_b64
                        ),
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        }
        if self.config.response_format_json:
            body["response_format"] = {"type": "json_object"}

        if include_engine_controls:
            ct_kwargs: dict[str, Any] = {"enable_thinking": self.config.enable_thinking}
            extra = dict(self.config.extra_body or {})
            extra_ct = extra.pop("chat_template_kwargs", None)
            if isinstance(extra_ct, dict):
                ct_kwargs.update(extra_ct)
            body["chat_template_kwargs"] = ct_kwargs
            for k, v in extra.items():
                body[k] = v
        return body

    def _build_headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _urlopen(self, req: urllib.request.Request, *, url: str, timeout_s: float) -> Any:
        if _is_loopback_url(url):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=timeout_s)
        return urllib.request.urlopen(req, timeout=timeout_s)

    def _call_endpoint_sync(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        images_b64: list[str],
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
        include_engine_controls: bool = True,
    ) -> tuple[str, float | None]:
        url = base_url.rstrip("/") + "/chat/completions"
        body = self._build_payload(
            model=model,
            images_b64=images_b64,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stream=False,
            include_engine_controls=include_engine_controls,
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=self._build_headers(api_key),
            method="POST",
        )
        with self._urlopen(req, url=url, timeout_s=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return _extract_choice_content(payload), None

    async def _call_endpoint_httpx(
        self,
        client: Any,
        *,
        base_url: str,
        model: str,
        api_key: str,
        images_b64: list[str],
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
        stream: bool,
        include_engine_controls: bool = True,
    ) -> tuple[str, float | None]:
        url = base_url.rstrip("/") + "/chat/completions"
        body = self._build_payload(
            model=model,
            images_b64=images_b64,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stream=stream,
            include_engine_controls=include_engine_controls,
        )
        headers = self._build_headers(api_key)
        t_req = time.perf_counter()

        async def _do_request() -> tuple[str, float | None]:
            if not stream:
                resp = await client.post(url, json=body, headers=headers, timeout=timeout_s)
                resp.raise_for_status()
                return _extract_choice_content(resp.json()), None

            chunks: list[str] = []
            ttft_ms: float | None = None
            async with client.stream("POST", url, json=body, headers=headers, timeout=timeout_s) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    piece = _parse_sse_delta_content(line)
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t_req) * 1000.0, 3)
                        chunks.append(piece)
            return "".join(chunks), ttft_ms

        return await asyncio.wait_for(_do_request(), timeout=timeout_s)

    def _health_check_sync(self, url: str, api_key: str, timeout_s: float) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        req = urllib.request.Request(url, headers=headers, method="GET")
        with self._urlopen(req, url=url, timeout_s=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def health_check(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Preflight check against OpenAI ``/v1/models`` to verify server & model readiness."""
        t0 = time.perf_counter()
        eff_timeout = timeout_s or min(5.0, self.config.timeout_s)
        models_url = self.config.base_url.rstrip("/") + "/models"
        api_key = os.environ.get(self.config.api_key_env, "")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        try:
            _sem, primary_client, _fb = self._ensure_async_primitives()
            if primary_client is not None:
                resp = await primary_client.get(models_url, headers=headers, timeout=eff_timeout)
                resp.raise_for_status()
                payload = resp.json()
            else:
                payload = await asyncio.to_thread(self._health_check_sync, models_url, api_key, eff_timeout)

            raw_models = payload.get("data") if isinstance(payload, dict) else None
            available = [
                str(item.get("id"))
                for item in (raw_models or [])
                if isinstance(item, dict) and item.get("id")
            ]
            model_matched = (not available) or (self.config.model in available)
            return {
                "ok": model_matched,
                "base_url": self.config.base_url,
                "model": self.config.model,
                "available_models": available,
                "model_matched": model_matched,
                "transport": "httpx" if primary_client is not None else "urllib",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "error": None if model_matched else f"model_not_found: {self.config.model} not in {available}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "base_url": self.config.base_url,
                "model": self.config.model,
                "available_models": [],
                "model_matched": False,
                "transport": "httpx" if (self.config.use_httpx and httpx is not None) else "urllib",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
        stream: bool | None = None,
        closeups_bgr: Sequence[np.ndarray] = (),
    ) -> VlmResponse:
        """``closeups_bgr`` go along as further pictures, enlarged if they are small."""
        t0 = time.perf_counter()
        eff_timeout = timeout_s or self.config.timeout_s
        eff_stream = self.config.stream if stream is None else stream
        images_b64 = [
            encode_bgr_jpeg_b64(image_bgr, max_edge=self.config.max_image_edge, quality=self.config.jpeg_quality)
        ]
        for closeup in closeups_bgr:
            images_b64.append(encode_bgr_jpeg_b64(closeup, max_edge=CLOSEUP_EDGE, min_edge=CLOSEUP_EDGE, quality=90))
        primary_key = os.environ.get(self.config.api_key_env, "")
        sem, primary_client, fallback_client = self._ensure_async_primitives()

        async with sem:
            try:
                if primary_client is not None:
                    text, ttft_ms = await self._call_endpoint_httpx(
                        primary_client,
                        base_url=self.config.base_url,
                        model=self.config.model,
                        api_key=primary_key,
                        images_b64=images_b64,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        timeout_s=eff_timeout,
                        stream=eff_stream,
                        include_engine_controls=True,
                    )
                else:
                    text, ttft_ms = await asyncio.to_thread(
                        self._call_endpoint_sync,
                        base_url=self.config.base_url,
                        model=self.config.model,
                        api_key=primary_key,
                        images_b64=images_b64,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        timeout_s=eff_timeout,
                        include_engine_controls=True,
                    )
                return VlmResponse(
                    text=text,
                    structured=_try_parse_json(text),
                    model=self.config.model,
                    provider=self.config.provider,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    ttft_ms=ttft_ms,
                )
            except Exception:
                if not (self.config.fallback_base_url and self.config.fallback_model):
                    raise
                fb_key = os.environ.get(self.config.fallback_api_key_env, "")
                if fallback_client is not None:
                    text, ttft_ms = await self._call_endpoint_httpx(
                        fallback_client,
                        base_url=self.config.fallback_base_url,
                        model=self.config.fallback_model,
                        api_key=fb_key,
                        images_b64=images_b64,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        timeout_s=eff_timeout,
                        stream=False,
                        include_engine_controls=False,
                    )
                else:
                    text, ttft_ms = await asyncio.to_thread(
                        self._call_endpoint_sync,
                        base_url=self.config.fallback_base_url,
                        model=self.config.fallback_model,
                        api_key=fb_key,
                        images_b64=images_b64,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        timeout_s=eff_timeout,
                        include_engine_controls=False,
                    )
                return VlmResponse(
                    text=text,
                    structured=_try_parse_json(text),
                    model=self.config.fallback_model,
                    provider=self.config.fallback_provider or "fallback",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    ttft_ms=ttft_ms,
                )


class FakeVlmClient:
    """Deterministic offline VLM client supporting structured Set-of-Mark responses."""

    def __init__(self, *, simulated_ms: float = 0.0, should_fail: bool = False) -> None:
        self.simulated_ms = simulated_ms
        self.should_fail = should_fail
        self.calls = 0
        self.last_user_prompt = ""
        self.last_closeups: Sequence[np.ndarray] = ()

    async def aclose(self) -> None:
        return None

    async def health_check(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return {
            "ok": not self.should_fail,
            "base_url": "fake://local",
            "model": "Qwen3-VL-4B-FP8-fake",
            "available_models": ["Qwen3-VL-4B-FP8-fake"],
            "model_matched": not self.should_fail,
            "transport": "fake",
            "latency_ms": 0.0,
            "error": "fake_vlm_unavailable" if self.should_fail else None,
        }

    async def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
        closeups_bgr: Sequence[np.ndarray] = (),
    ) -> VlmResponse:
        self.calls += 1
        self.last_user_prompt = user_prompt
        self.last_closeups = closeups_bgr
        t0 = time.perf_counter()
        if self.simulated_ms > 0:
            await asyncio.sleep(self.simulated_ms / 1000.0)
        if self.should_fail:
            raise RuntimeError("fake_vlm_unavailable")
        structured = {
            "semantic_answer": "【1】正面向机器人微笑，手里拿着一个浅蓝色陶瓷杯。",
            "scene_summary": "桌面近处有一位互动者，桌面上放着水杯。",
            "emotion": "happy",
            "person_emotions": {"P1": "happy moderate", "P2": "neutral"},
        }
        return VlmResponse(
            text=json.dumps(structured, ensure_ascii=False),
            structured=structured,
            model="Qwen3-VL-4B-FP8-fake",
            provider="fake",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            ttft_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
