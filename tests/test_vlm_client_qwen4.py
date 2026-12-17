"""Unit tests for upgraded high-concurrency OpenAICompatVlmClient & RTX 5090 Qwen4 config."""

from __future__ import annotations

import asyncio
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from vision_v3.config import SemanticVlmConfig, load_server_config
from vision_v3.semantic.vlm_client import OpenAICompatVlmClient, _try_parse_json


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
    assert cfg.semantic_vlm.max_concurrency == 16
    assert cfg.semantic_vlm.enable_thinking is False
    assert cfg.semantic_vlm.response_format_json is True
    assert cfg.semantic_vlm.stream is True

    cfg35 = load_server_config(root / "config/server.5090_qwen35_9b.json")
    assert cfg35.semantic_vlm.provider == "llama_cpp"
    assert cfg35.semantic_vlm.model == "Qwen3.5-9B"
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
                assert hc["transport"] == "httpx"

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
        assert body0["stream"] is True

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
