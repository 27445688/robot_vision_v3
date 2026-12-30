"""Unit tests for upgraded high-concurrency OpenAICompatVlmClient & RTX 5090 Qwen4 config."""

from __future__ import annotations

import asyncio
import base64
import http.server
import io
import json
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from vision_v3.config import SemanticVlmConfig, load_server_config
from vision_v3.semantic import vlm_client as vlm_client_mod
from vision_v3.semantic.vlm_client import OpenAICompatVlmClient, _parse_sse_delta_content, _try_parse_json


class _MockOpenAIState:
    def __init__(self, *, delay_s: float = 0.05) -> None:
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.captured_bodies: list[dict[str, Any]] = []
        self.models = ["Qwen4-35B-A3B"]


def _start_mock_server(state: _MockOpenAIState) -> tuple[socketserver.ThreadingTCPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                payload = {"object": "list", "data": [{"id": m, "object": "model"} for m in state.models]}
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.in_flight += 1
                state.max_in_flight = max(state.max_in_flight, state.in_flight)
                state.captured_bodies.append(body)
            try:
                time.sleep(state.delay_s)
                content = json.dumps(
                    {
                        "semantic_answer": "【1】正面向机器人微笑挥手。",
                        "scene_summary": "桌面近处有一位互动者。",
                        "emotion": "happy",
                        "person_emotions": {"P1": "happy"},
                    },
                    ensure_ascii=False,
                )
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    mid = len(content) // 2
                    for part in (content[:mid], content[mid:]):
                        chunk = {"choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.01)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    resp = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                    }
                    raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
            finally:
                with state.lock:
                    state.in_flight -= 1

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


def test_5090_qwen4_config_strict_validation() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_server_config(root / "config/server.5090_qwen4.json")
    assert cfg.semantic_vlm.provider == "llama_cpp"
    assert cfg.semantic_vlm.model == "Qwen4-35B-A3B"
    assert cfg.semantic_vlm.max_concurrency == 6
    assert cfg.semantic_vlm.timeout_s == 6.0
    assert cfg.semantic_vlm.max_tokens == 256
    assert cfg.semantic_vlm.enable_thinking is False
    assert cfg.semantic_vlm.response_format_json is True
    assert cfg.semantic_vlm.stream is True

    cfg35 = load_server_config(root / "config/server.5090_qwen35_9b.json")
    assert cfg35.semantic_vlm.provider == "llama_cpp"
    assert cfg35.semantic_vlm.model == "Qwen3.5-9B"
    assert cfg35.semantic_vlm.max_concurrency == 10
    assert cfg35.semantic_vlm.max_tokens == 256
    assert cfg35.semantic_vlm.enable_thinking is False
    assert cfg35.semantic_vlm.response_format_json is True

    with pytest.raises(ValidationError):
        SemanticVlmConfig(max_concurrency=0)
    with pytest.raises(ValidationError):
        SemanticVlmConfig(unknown_extra_field=123)  # type: ignore[call-arg]


def test_try_parse_json_handles_think_tags_and_fences() -> None:
    raw = '<think>internal reasoning</think>\n```json\n{"emotion": "happy", "scene_summary": "ok"}\n```'
    parsed = _try_parse_json(raw)
    assert parsed == {"emotion": "happy", "scene_summary": "ok"}


def test_openai_compat_vlm_client_httpx_pool_backpressure_streaming_and_health() -> None:
    state = _MockOpenAIState(delay_s=0.06)
    server, base_url = _start_mock_server(state)
    img = np.full((240, 320, 3), 100, dtype=np.uint8)
    has_httpx = vlm_client_mod.httpx is not None
    try:
        cfg = SemanticVlmConfig(
            provider="llama_cpp",
            base_url=base_url,
            model="Qwen4-35B-A3B",
            max_concurrency=3,
            max_tokens=160,
            enable_thinking=False,
            response_format_json=True,
            stream=True,
            use_httpx=True,
            extra_body={"cache_prompt": True},
            fallback_base_url=None,
            fallback_model=None,
        )
        client = OpenAICompatVlmClient(cfg)

        async def run() -> None:
            try:
                hc = await client.health_check()
                assert hc["ok"] is True
                assert hc["model_matched"] is True
                assert hc["transport"] == ("httpx" if has_httpx else "urllib")

                # Fire 9 concurrent requests while max_concurrency=3 -> backpressure caps in-flight <= 3
                resps = await asyncio.gather(
                    *(
                        client.analyze(img, system_prompt="SYS", user_prompt=f"req-{i}")
                        for i in range(9)
                    )
                )
                assert len(resps) == 9
                for r in resps:
                    assert r.structured is not None
                    assert r.structured["emotion"] == "happy"
                    if has_httpx:
                        assert r.ttft_ms is not None and r.ttft_ms > 0.0
            finally:
                await client.aclose()

        asyncio.run(run())
        assert state.max_in_flight <= 3
        assert len(state.captured_bodies) == 9
        body0 = state.captured_bodies[0]
        assert body0["chat_template_kwargs"] == {"enable_thinking": False}
        assert body0["response_format"] == {"type": "json_object"}
        assert body0["cache_prompt"] is True
        assert body0["stream"] is has_httpx

        # Verify urllib zero-dependency fallback path & missing model health_check
        state.models = ["Other-Model"]
        fb_cfg = cfg.model_copy(update={"use_httpx": False, "stream": False})
        fb_client = OpenAICompatVlmClient(fb_cfg)

        async def run_urllib() -> None:
            hc_miss = await fb_client.health_check()
            assert hc_miss["ok"] is False
            assert hc_miss["transport"] == "urllib"
            resp = await fb_client.analyze(img, system_prompt="SYS", user_prompt="urllib-req")
            assert resp.structured is not None
            assert resp.structured["emotion"] == "happy"

        asyncio.run(run_urllib())
    finally:
        server.shutdown()
        server.server_close()


def test_httpx_streaming_sse_parsing_and_total_deadline() -> None:
    """Verify SSE delta extraction, TTFT capture, and hard total deadline without requiring httpx."""
    assert _parse_sse_delta_content("") is None
    assert _parse_sse_delta_content("data: [DONE]") is None
    assert _parse_sse_delta_content("data: not-json") is None
    assert _parse_sse_delta_content('data: {"choices":[{"delta":{"content":"你好"}}]}') == "你好"

    closed_flag = False

    class _FakeStreamResp:
        def __init__(self, lines: list[str], delay_per_line_s: float) -> None:
            self._lines = lines
            self._delay = delay_per_line_s

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            for line in self._lines:
                await asyncio.sleep(self._delay)
                yield line

    class _FakeStreamCtx:
        def __init__(self, resp: _FakeStreamResp) -> None:
            self._resp = resp

        async def __aenter__(self) -> _FakeStreamResp:
            return self._resp

        async def __aexit__(self, exc_type, exc, tb) -> None:
            nonlocal closed_flag
            closed_flag = True

    class _FakeAsyncClient:
        def __init__(self, lines: list[str], delay_per_line_s: float) -> None:
            self._lines = lines
            self._delay = delay_per_line_s

        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamCtx:
            return _FakeStreamCtx(_FakeStreamResp(self._lines, self._delay))

    cfg = SemanticVlmConfig(provider="llama_cpp", model="Qwen4-35B-A3B", stream=True, timeout_s=1.0)
    client = OpenAICompatVlmClient(cfg)

    fast_lines = [
        'data: {"choices":[{"delta":{"content":"{\\"emotion\\":"}}]}',
        'data: {"choices":[{"delta":{"content":"\\"happy\\"}"}}]}',
        "data: [DONE]",
    ]

    async def run_fast_and_slow() -> None:
        text, ttft_ms = await client._call_endpoint_httpx(
            _FakeAsyncClient(fast_lines, delay_per_line_s=0.005),
            base_url=cfg.base_url,
            model=cfg.model,
            api_key="",
            images_b64=["AAAA"],
            system_prompt="SYS",
            user_prompt="USER",
            timeout_s=1.0,
            stream=True,
        )
        assert text == '{"emotion":"happy"}'
        assert ttft_ms is not None and ttft_ms >= 0.0

        # Slow-drip stream: 10 chunks x 40ms = 400ms total; hard deadline 0.09s must cancel & close cleanly.
        nonlocal closed_flag
        closed_flag = False
        slow_lines = ['data: {"choices":[{"delta":{"content":"x"}}]}'] * 10
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError):
            await client._call_endpoint_httpx(
                _FakeAsyncClient(slow_lines, delay_per_line_s=0.04),
                base_url=cfg.base_url,
                model=cfg.model,
                api_key="",
                images_b64=["AAAA"],
                system_prompt="SYS",
                user_prompt="USER",
                timeout_s=0.09,
                stream=True,
            )
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.30
        assert closed_flag is True

    asyncio.run(run_fast_and_slow())


def test_aclose_really_closes_the_http_pool() -> None:
    pytest.importorskip("httpx")
    state = _MockOpenAIState(delay_s=0.0)
    server, base_url = _start_mock_server(state)
    cfg = SemanticVlmConfig(
        provider="llama_cpp",
        base_url=base_url,
        model="Qwen4-35B-A3B",
        fallback_base_url=base_url,
        fallback_model="Qwen4-35B-A3B",
    )

    async def run() -> None:
        client = OpenAICompatVlmClient(cfg)
        assert (await client.health_check())["ok"] is True
        primary, fallback = client._primary_client, client._fallback_client
        await client.aclose()
        assert primary.is_closed and fallback.is_closed

        # Closing twice is harmless, and later use opens a fresh pool
        await client.aclose()
        assert (await client.health_check())["ok"] is True
        await client.aclose()

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()


def test_closeups_go_along_as_further_and_enlarged_pictures(monkeypatch) -> None:
    client = OpenAICompatVlmClient(SemanticVlmConfig(provider="llama_cpp", base_url="http://127.0.0.1:1/v1"))
    sent: list[dict] = []

    async def answer(_client, *, images_b64, system_prompt, user_prompt, model, stream, **_rest):
        payload = dict(images_b64=images_b64, system_prompt=system_prompt, user_prompt=user_prompt)
        sent.append(client._build_payload(model=model, stream=stream, **payload))
        return "{}", None

    monkeypatch.setattr(client, "_call_endpoint_httpx", answer)
    picture, face = np.zeros((720, 1280, 3), np.uint8), np.zeros((120, 100, 3), np.uint8)

    async def look() -> None:
        await client.analyze(picture, system_prompt="S", user_prompt="U")
        await client.analyze(picture, system_prompt="S", user_prompt="U", closeups_bgr=[face])
        await client.analyze(picture, system_prompt="S", user_prompt="U", closeups_bgr=[face, face.transpose(1, 0, 2)])
        await client.aclose()

    asyncio.run(look())
    sizes = []
    for body in sent:
        *pictures, text = body["messages"][1]["content"]
        assert text == {"type": "text", "text": "U"}
        jpegs = [base64.b64decode(p["image_url"]["url"].split(",")[1]) for p in pictures]
        sizes.append([Image.open(io.BytesIO(jpeg)).size for jpeg in jpegs])
    assert sizes == [[(768, 432)], [(768, 432), (280, 336)], [(768, 432), (280, 336), (336, 280)]]
