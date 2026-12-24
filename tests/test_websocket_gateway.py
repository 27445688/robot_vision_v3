"""Cross-platform offline unit & integration tests for bidirectional WS /ws/v3/robot/{robot_id}.

Uses an in-memory async ``_InMemoryWebSocket`` to drive ``handle_robot_websocket`` directly so
100% of WebSocket protocol tests execute reliably even on machines without ``httpx`` / ``httpx2``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from edge_sender.stereo_sxs import build_stereo_packet
from edge_sender.ws_client import (
    MAX_TRACKED_FRAME_TIMESTAMPS,
    EdgeVisionWsClient,
    encode_bgr_to_jpeg,
    pack_stereo_packet_to_ws_binary,
)
from vision_v3.config import (
    AttentionThresholds,
    GalleryConfig,
    HostCalibrationConfig,
    IdentityThresholds,
    LiveCalibrationStore,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.contracts.messages import AsrEvent
from vision_v3.gateway.auth import check_http_auth, check_ws_auth
from vision_v3.gateway.http_api import create_app
from vision_v3.gateway.ws_protocol import (
    handle_brain_websocket,
    handle_robot_websocket,
    unpack_ws_binary_frame,
)
from vision_v3.session.manager import SessionManager


class _InMemoryWebSocket:
    """Minimal FastAPI/Starlette WebSocket test double backed by asyncio.Queues."""

    def __init__(
        self,
        *,
        headers: dict[str, str] | None = None,
        query_params: dict[str, str] | None = None,
    ) -> None:
        self._in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.headers: dict[str, str] = dict(headers or {})
        self.query_params: dict[str, str] = dict(query_params or {})
        self.accepted = False
        self.closed = False
        self.close_code: int | None = None

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.closed = True
        self.close_code = code
        await self._in_q.put({"type": "websocket.disconnect", "code": code})

    async def receive(self) -> dict[str, Any]:
        return await self._in_q.get()

    async def send_json(self, data: dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("socket closed")
        await self._out_q.put(data)

    # Client-side helpers
    async def client_send_json(self, data: dict[str, Any]) -> None:
        await self._in_q.put({"type": "websocket.receive", "text": json.dumps(data, ensure_ascii=False)})

    async def client_send_bytes(self, data: bytes) -> None:
        await self._in_q.put({"type": "websocket.receive", "bytes": data})

    async def client_recv_json(self, *, timeout_s: float = 3.0) -> dict[str, Any]:
        return await asyncio.wait_for(self._out_q.get(), timeout=timeout_s)

    async def client_disconnect(self) -> None:
        self.closed = True
        await self._in_q.put({"type": "websocket.disconnect", "code": 1000})


def _make_test_app(tmp_path: Path, *, async_semantic: bool = True):
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool={
            "stereo_depth": StereoDepthPoolConfig(target_hz=4.0, async_stereo=True),
        },
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=async_semantic),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    cal = LiveCalibrationStore(
        HostCalibrationConfig(
            attention=AttentionThresholds(send_gaze_target=True),
            identity=IdentityThresholds(face_min_votes=1, face_vote_window=2),
        )
    )
    mgr = SessionManager(srv, calibration_store=cal)
    return create_app(mgr), mgr


def test_ws_binary_frame_pack_unpack_roundtrip_and_client_bounds() -> None:
    left = np.full((120, 160, 3), 120, dtype=np.uint8)
    right = np.full((120, 160, 3), 120, dtype=np.uint8)
    pkt = build_stereo_packet(
        robot_id="r_bin",
        frame_id=7,
        device_ts_ms=2500,
        left_bgr=left,
        right_bgr=right,
        doa_deg=12.5,
        doa_confidence=0.9,
        vad_active=True,
    )
    blob = pack_stereo_packet_to_ws_binary(pkt, jpeg_quality=80)
    header, jpeg = unpack_ws_binary_frame(blob)
    assert header["meta"]["robot_id"] == "r_bin"
    assert header["meta"]["frame_id"] == 7
    assert header["telemetry"]["doa_deg"] == 12.5
    assert jpeg[:2] == b"\xff\xd8"  # valid JPEG SOI marker

    # Verify EdgeVisionWsClient bounds tracked frame timestamps even when frames are dropped server-side
    client = EdgeVisionWsClient("ws://127.0.0.1:8780", "r_bin")
    for fid in range(1, MAX_TRACKED_FRAME_TIMESTAMPS + 50):
        client._record_sent_frame_ts(fid, float(fid))
    assert len(client._send_ts_by_frame) == MAX_TRACKED_FRAME_TIMESTAMPS
    assert 1 not in client._send_ts_by_frame
    assert (MAX_TRACKED_FRAME_TIMESTAMPS + 49) in client._send_ts_by_frame


def test_ws_bidirectional_binary_telemetry_asr_directive_and_async_push(tmp_path: Path) -> None:
    app, mgr = _make_test_app(tmp_path, async_semantic=True)
    # Confirm FastAPI registers the WS route
    ws_paths = {getattr(r, "path", None) for r in app.routes}
    assert "/ws/v3/robot/{robot_id}" in ws_paths

    face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
    mgr.gallery_manager.register(tenant_id="default", face_id="u1", name="王小明", crops_bgr=[face_img, face_img])

    left = np.full((240, 320, 3), 120, dtype=np.uint8)
    right = np.full((240, 320, 3), 120, dtype=np.uint8)

    async def _run() -> None:
        ws = _InMemoryWebSocket()
        srv_task = asyncio.create_task(handle_robot_websocket(ws, "robot_ws_1", mgr))  # type: ignore[arg-type]
        try:
            # 1. Ping / Pong
            await ws.client_send_json({"type": "ping", "ts_ms": 12345})
            pong = await ws.client_recv_json()
            assert ws.accepted is True
            assert pong["type"] == "pong" and pong["ts_ms"] == 12345

            # 2. Standalone telemetry uplink with ack
            await ws.client_send_json(
                {
                    "type": "telemetry",
                    "ack": True,
                    "payload": {
                        "robot_id": "robot_ws_1",
                        "device_ts_ms": 2000,
                        "doa_deg": 0.0,
                        "doa_confidence": 0.95,
                        "vad_active": True,
                    },
                }
            )
            ack = await ws.client_recv_json()
            assert ack["type"] == "telemetry_ack" and ack["device_ts_ms"] == 2000

            # 3. Zero-Base64 binary SxS stereo frame -> gaze_target + instant async vision_feedback push!
            pkt1 = build_stereo_packet(
                robot_id="robot_ws_1",
                frame_id=1,
                device_ts_ms=2000,
                left_bgr=left,
                right_bgr=right,
                doa_deg=0.0,
                doa_confidence=0.95,
                vad_active=True,
            )
            await ws.client_send_bytes(pack_stereo_packet_to_ws_binary(pkt1))
            got = [await ws.client_recv_json(), await ws.client_recv_json()]
            by_type = {m["type"]: m for m in got}
            assert "gaze_target" in by_type and "vision_feedback" in by_type
            gaze_msg = by_type["gaze_target"]
            fb_msg = by_type["vision_feedback"]
            assert gaze_msg["gaze_target"]["target_name"] == "王小明"
            assert gaze_msg["gaze_target"]["distance_m"] is not None
            assert fb_msg["source"] == "async_frame"
            assert "visualllm_v2" in fb_msg["compat_v2"]

            # 4. Next frame must NOT duplicate the already-pushed async vision_feedback!
            pkt2 = build_stereo_packet(
                robot_id="robot_ws_1",
                frame_id=2,
                device_ts_ms=2066,
                left_bgr=left,
                right_bgr=right,
            )
            await ws.client_send_bytes(pack_stereo_packet_to_ws_binary(pkt2))
            gaze2 = await ws.client_recv_json()
            assert gaze2["type"] == "gaze_target"
            assert "feedback" not in gaze2
            assert "visualllm_v2" not in gaze2["compat_v2"]

            # 5. Text Base64 frame fallback
            b64_img = base64.b64encode(encode_bgr_to_jpeg(pkt2.sxs_bgr)).decode("ascii")
            await ws.client_send_json(
                {
                    "type": "frame",
                    "meta": {
                        "robot_id": "robot_ws_1",
                        "frame_id": 3,
                        "device_ts_ms": 2132,
                        "layout": "sxs",
                        "width": pkt2.meta.width,
                        "height": pkt2.meta.height,
                    },
                    "image_jpeg_b64": b64_img,
                }
            )
            gaze3 = await ws.client_recv_json()
            assert gaze3["type"] == "gaze_target" and gaze3["frame_id"] == 3

            # 6. ASR event over WS -> real-time vision_feedback push with local name binding & aligned frame_id
            await ws.client_send_json(
                {
                    "type": "asr",
                    "payload": {
                        "robot_id": "robot_ws_1",
                        "utterance_id": "utt_ws_1",
                        "text": "你看看我手里这个杯子好看吗",
                        "is_final": True,
                        "ts_ms": 2150,
                    },
                }
            )
            asr_fb = await ws.client_recv_json()
            assert asr_fb["type"] == "vision_feedback" and asr_fb["source"] == "asr"
            assert asr_fb["feedback"]["utterance_id"] == "utt_ws_1"
            assert "（王小明）" in asr_fb["feedback"]["semantic_answer"]
            assert asr_fb["compat_v2"]["visualllm_v2"]["frame_id"] == asr_fb["feedback"]["frame_id"]

            # 7. Directive over WS -> directive_result
            await ws.client_send_json(
                {
                    "type": "directive",
                    "payload": {
                        "robot_id": "robot_ws_1",
                        "request_id": "dir_ws_1",
                        "action": "ask_vision",
                        "question": "桌上有什么",
                        "ts_ms": 2200,
                    },
                }
            )
            dir_msg = await ws.client_recv_json()
            assert dir_msg["type"] == "directive_result"
            assert dir_msg["result"]["ok"] is True
            assert dir_msg["result"]["feedback"]["request_id"] == "dir_ws_1"

            # 8. Malformed binary/JSON messages return structured error without closing socket
            await ws.client_send_bytes(b"\x00\x00\x00\x05bad")
            err1 = await ws.client_recv_json()
            assert err1["type"] == "error" and err1["code"] == "invalid_binary_frame"

            # Atomic validation: corrupted frame with valid telemetry must NOT mutate session telemetry
            sess = mgr.get_or_create("robot_ws_1")
            prev_tel = sess.attention._latest_telemetry
            await ws.client_send_json(
                {
                    "type": "frame",
                    "telemetry": {"robot_id": "robot_ws_1", "device_ts_ms": 99999, "doa_deg": -45.0},
                    "meta": {"bad_field": True},
                    "image_jpeg_b64": b64_img,
                }
            )
            err_atomic = await ws.client_recv_json()
            assert err_atomic["type"] == "error" and err_atomic["code"] == "invalid_frame"
            assert sess.attention._latest_telemetry is prev_tel

            await ws.client_send_json({"type": "telemetry", "payload": {"robot_id": "other_robot", "device_ts_ms": 2300}})
            err2 = await ws.client_recv_json()
            assert err2["type"] == "error" and err2["code"] == "invalid_telemetry"

            # Socket is still alive after errors
            await ws.client_send_json({"type": "ping", "ts_ms": 999})
            assert (await ws.client_recv_json())["type"] == "pong"
        finally:
            await ws.client_disconnect()
            await srv_task

        # 9. After disconnect, session callback is cleanly cleared
        sess = mgr.get_or_create("robot_ws_1")
        assert sess._on_async_feedback is None

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_ws_reconnect_preserves_handler_and_partial_asr_short_circuits(tmp_path: Path) -> None:
    _app, mgr = _make_test_app(tmp_path, async_semantic=True)

    async def _run() -> None:
        # 1. Partial non-visual ASR on empty frame ring must return immediately (< 80ms, NOT wait 250ms!)
        sess_empty = mgr.get_or_create("robot_empty_asr")
        t0 = time.perf_counter()
        fb = await sess_empty.handle_asr(
            AsrEvent(robot_id="robot_empty_asr", utterance_id="u_part", text="今天天气", is_final=False, ts_ms=1000)
        )
        assert fb is None
        assert (time.perf_counter() - t0) * 1000.0 < 80.0

        # 2. Overlapping reconnect: closing ws1 must NOT clear ws2's active callback
        ws1 = _InMemoryWebSocket()
        t1 = asyncio.create_task(handle_robot_websocket(ws1, "robot_reconn", mgr))  # type: ignore[arg-type]
        await ws1.client_send_json({"type": "ping", "ts_ms": 1})
        assert (await ws1.client_recv_json())["type"] == "pong"
        sess = mgr.get_or_create("robot_reconn")
        h1 = sess._on_async_feedback
        assert h1 is not None

        ws2 = _InMemoryWebSocket()
        t2 = asyncio.create_task(handle_robot_websocket(ws2, "robot_reconn", mgr))  # type: ignore[arg-type]
        await ws2.client_send_json({"type": "ping", "ts_ms": 2})
        assert (await ws2.client_recv_json())["type"] == "pong"
        h2 = sess._on_async_feedback
        assert h2 is not None and h2 is not h1

        await ws1.client_disconnect()
        await t1
        assert sess._on_async_feedback is h2

        await ws2.client_send_json({"type": "ping", "ts_ms": 3})
        assert (await ws2.client_recv_json())["type"] == "pong"
        await ws2.client_disconnect()
        await t2
        assert sess._on_async_feedback is None

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_optional_unified_http_and_ws_auth(tmp_path: Path, monkeypatch) -> None:
    app, mgr = _make_test_app(tmp_path, async_semantic=True)
    ws_paths = {getattr(r, "path", None) for r in app.routes}
    assert "/ws/v3/brain/{robot_id}" in ws_paths

    async def _asgi_get(
        path: str, headers: dict[str, str] | None = None, *, query_string: str = ""
    ) -> tuple[int, dict[str, str], str]:
        raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_string.encode("ascii"),
            "headers": raw_headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8780),
        }
        status_code = 500
        resp_headers: dict[str, str] = {}
        body_parts: list[bytes] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            nonlocal status_code, resp_headers
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])
                resp_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in msg.get("headers", [])}
            elif msg["type"] == "http.response.body":
                body_parts.append(msg.get("body", b""))

        await app(scope, receive, send)
        return status_code, resp_headers, b"".join(body_parts).decode("utf-8", errors="replace")

    async def _run() -> None:
        # 1. Auth env unset -> open for local dev
        monkeypatch.delenv("VISION_V3_API_TOKEN", raising=False)
        st, _, _ = await _asgi_get("/api/v3/schemas")
        assert st == 200
        assert check_http_auth({}, "VISION_V3_API_TOKEN") is True

        # 2. Auth env set -> /health stays open, /api/v3/* & OpenAPI docs require matching token
        monkeypatch.setenv("VISION_V3_API_TOKEN", "top-secret-5090")
        st_health, _, _ = await _asgi_get("/health")
        assert st_health == 200

        st_no_auth, hdrs_401, _ = await _asgi_get("/api/v3/schemas")
        assert st_no_auth == 401
        assert hdrs_401.get("www-authenticate") == "Bearer"

        for doc_path in ("/docs", "/redoc", "/openapi.json"):
            st_doc_unauth, _, _ = await _asgi_get(doc_path)
            assert st_doc_unauth == 401
            st_doc_ok, _, _ = await _asgi_get(doc_path, {"Authorization": "Bearer top-secret-5090"})
            assert st_doc_ok == 200

        st_bad, _, _ = await _asgi_get("/api/v3/schemas", {"Authorization": "Bearer wrong"})
        assert st_bad == 401

        st_bearer, _, _ = await _asgi_get("/api/v3/schemas", {"Authorization": "Bearer top-secret-5090"})
        assert st_bearer == 200

        st_apikey, _, _ = await _asgi_get("/api/v3/schemas", {"X-API-Key": "top-secret-5090"})
        assert st_apikey == 200

        # 3. Metrics endpoint (JSON + Prometheus exposition) protected by same auth middleware
        st_m_unauth, _, _ = await _asgi_get("/api/v3/metrics")
        assert st_m_unauth == 401
        st_m_json, _, body_json = await _asgi_get("/api/v3/metrics", {"Authorization": "Bearer top-secret-5090"})
        assert st_m_json == 200
        parsed_m = json.loads(body_json)
        assert "active_robots" in parsed_m and "face_reid_skip_rate" in parsed_m

        st_m_prom, _, body_prom = await _asgi_get(
            "/api/v3/metrics",
            {"Authorization": "Bearer top-secret-5090"},
            query_string="format=prometheus",
        )
        assert st_m_prom == 200
        assert "vision_v3_active_robots" in body_prom
        assert "vision_v3_face_reid_skip_rate" in body_prom

        # WS Robot & Brain reject unauthorized BEFORE accept with code 4401
        ws_unauth = _InMemoryWebSocket()
        await handle_robot_websocket(ws_unauth, "r_auth", mgr)  # type: ignore[arg-type]
        assert ws_unauth.accepted is False and ws_unauth.close_code == 4401

        ws_brain_bad = _InMemoryWebSocket(query_params={"token": "nope"})
        await handle_brain_websocket(ws_brain_bad, "r_auth", mgr)  # type: ignore[arg-type]
        assert ws_brain_bad.accepted is False and ws_brain_bad.close_code == 4401

        # WS accepts Bearer header OR ?token= query param
        ws_ok = _InMemoryWebSocket(headers={"Authorization": "Bearer top-secret-5090"})
        assert check_ws_auth(ws_ok, "VISION_V3_API_TOKEN") is True
        t_ok = asyncio.create_task(handle_brain_websocket(ws_ok, "r_auth", mgr))  # type: ignore[arg-type]
        init_state = await ws_ok.client_recv_json()
        assert ws_ok.accepted is True and init_state["type"] == "session_state"
        await ws_ok.client_disconnect()
        await t_ok

        ws_q = _InMemoryWebSocket(query_params={"token": "top-secret-5090"})
        t_q = asyncio.create_task(handle_robot_websocket(ws_q, "r_auth", mgr))  # type: ignore[arg-type]
        await ws_q.client_send_json({"type": "ping", "ts_ms": 42})
        assert (await ws_q.client_recv_json())["type"] == "pong"
        await ws_q.client_disconnect()
        await t_q

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_brain_ws_channel_parallel_pubsub_with_robot_ws(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("VISION_V3_API_TOKEN", raising=False)
    _app, mgr = _make_test_app(tmp_path, async_semantic=True)
    face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
    mgr.gallery_manager.register(tenant_id="default", face_id="u1", name="王小明", crops_bgr=[face_img, face_img])
    left = np.full((240, 320, 3), 120, dtype=np.uint8)
    right = np.full((240, 320, 3), 120, dtype=np.uint8)

    async def _run() -> None:
        ws_robot = _InMemoryWebSocket()
        ws_brain = _InMemoryWebSocket(query_params={"gaze_summary_hz": "2.0"})
        t_robot = asyncio.create_task(handle_robot_websocket(ws_robot, "robot_3end", mgr))  # type: ignore[arg-type]
        t_brain = asyncio.create_task(handle_brain_websocket(ws_brain, "robot_3end", mgr))  # type: ignore[arg-type]
        try:
            # 1. Brain receives initial session_state immediately on connect
            init_msg = await ws_brain.client_recv_json()
            assert init_msg["type"] == "session_state" and init_msg["robot_id"] == "robot_3end"

            # 2. Robot streams binary SxS frame -> BOTH Robot and Brain receive real-time pushes!
            pkt = build_stereo_packet(
                robot_id="robot_3end",
                frame_id=1,
                device_ts_ms=2000,
                left_bgr=left,
                right_bgr=right,
                doa_deg=0.0,
                doa_confidence=0.95,
                vad_active=True,
            )
            await ws_robot.client_send_bytes(pack_stereo_packet_to_ws_binary(pkt))
            r_msgs = [await ws_robot.client_recv_json(), await ws_robot.client_recv_json()]
            assert {m["type"] for m in r_msgs} == {"gaze_target", "vision_feedback"}

            b_msgs = [await ws_brain.client_recv_json(), await ws_brain.client_recv_json()]
            b_by_type = {m["type"]: m for m in b_msgs}
            assert set(b_by_type) == {"gaze_summary", "vision_feedback"}
            assert b_by_type["gaze_summary"]["gaze_target"]["target_name"] == "王小明"
            assert b_by_type["gaze_summary"]["people_count"] == 1
            assert b_by_type["vision_feedback"]["source"] == "async_frame"

            # 3. Brain sends ASR directly on Brain channel -> Brain AND Robot receive vision_feedback!
            await ws_brain.client_send_json(
                {
                    "type": "asr",
                    "payload": {
                        "utterance_id": "brain_utt_1",
                        "text": "你看看我手里这个杯子好看吗",
                        "is_final": True,
                        "ts_ms": 2050,
                    },
                }
            )
            b_asr = await ws_brain.client_recv_json()
            assert b_asr["type"] == "vision_feedback" and b_asr["source"] == "asr"
            assert b_asr["feedback"]["utterance_id"] == "brain_utt_1"
            assert "（王小明）" in b_asr["feedback"]["semantic_answer"]

            r_asr = await ws_robot.client_recv_json()
            assert r_asr["type"] == "vision_feedback" and r_asr["source"] == "asr"
            assert r_asr["feedback"]["utterance_id"] == "brain_utt_1"

            # 4. Brain sends look_at directive -> Robot immediately receives gaze_target push!
            await ws_brain.client_send_json(
                {
                    "type": "directive",
                    "payload": {
                        "request_id": "brain_dir_1",
                        "action": "look_at",
                        "target_name": "王小明",
                        "ts_ms": 2100,
                    },
                }
            )
            b_dir_msgs = [await ws_brain.client_recv_json(), await ws_brain.client_recv_json()]
            b_dir_types = {m["type"]: m for m in b_dir_msgs}
            assert set(b_dir_types) == {"gaze_summary", "directive_result"}
            assert b_dir_types["directive_result"]["result"]["ok"] is True
            assert b_dir_types["gaze_summary"]["gaze_target"]["mode"] == "directive"

            r_dir_gaze = await ws_robot.client_recv_json()
            assert r_dir_gaze["type"] == "gaze_target" and r_dir_gaze["source"] == "directive"
            assert r_dir_gaze["gaze_target"]["mode"] == "directive"
            assert r_dir_gaze["gaze_target"]["request_id"] == "brain_dir_1"

            # 5. Brain get_state & unsupported binary guard
            await ws_brain.client_send_bytes(b"raw")
            err = await ws_brain.client_recv_json()
            assert err["type"] == "error" and err["code"] == "unsupported_binary"

            await ws_brain.client_send_json({"type": "get_state"})
            st_msg = await ws_brain.client_recv_json()
            assert st_msg["type"] == "session_state" and st_msg["state"]["frames_processed"] == 1
        finally:
            await ws_robot.client_disconnect()
            await ws_brain.client_disconnect()
            await asyncio.gather(t_robot, t_brain)

        # Zero listener leaks after both sockets close
        sess = mgr.get_or_create("robot_3end")
        assert sess._on_async_feedback is None
        assert sess._feedback_listeners == []
        assert sess._gaze_listeners == []

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_p1_ws_hardening_slow_subscriber_isolation_and_directive_dedup(tmp_path: Path, monkeypatch) -> None:
    from vision_v3.semantic.service import UnifiedSemanticService
    from vision_v3.semantic.vlm_client import FakeVlmClient

    monkeypatch.delenv("VISION_V3_API_TOKEN", raising=False)
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool={"stereo_depth": StereoDepthPoolConfig(target_hz=4.0, async_stereo=True)},
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=True),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    cal = LiveCalibrationStore(
        HostCalibrationConfig(
            attention=AttentionThresholds(send_gaze_target=True),
            identity=IdentityThresholds(face_min_votes=1, face_vote_window=2),
        )
    )
    sem = UnifiedSemanticService(srv.semantic_vlm, client=FakeVlmClient(simulated_ms=80.0))
    mgr = SessionManager(srv, calibration_store=cal, semantic_service=sem)
    face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
    mgr.gallery_manager.register(tenant_id="default", face_id="u1", name="王小明", crops_bgr=[face_img, face_img])
    left = np.full((240, 320, 3), 120, dtype=np.uint8)
    right = np.full((240, 320, 3), 120, dtype=np.uint8)

    class _StallingWebSocket(_InMemoryWebSocket):
        async def send_json(self, data: dict[str, Any]) -> None:
            if data.get("type") == "vision_feedback":
                await asyncio.sleep(5.0)  # simulate stalled TCP peer
            await super().send_json(data)

    async def _run() -> None:
        ws_robot = _InMemoryWebSocket()
        ws_brain = _InMemoryWebSocket(query_params={"gaze_summary_hz": "0"})
        ws_slow_brain = _StallingWebSocket(query_params={"gaze_summary_hz": "0"})

        t_robot = asyncio.create_task(handle_robot_websocket(ws_robot, "r_p1", mgr, send_timeout_s=0.08))  # type: ignore[arg-type]
        t_brain = asyncio.create_task(handle_brain_websocket(ws_brain, "r_p1", mgr, send_timeout_s=0.08))  # type: ignore[arg-type]
        t_slow = asyncio.create_task(handle_brain_websocket(ws_slow_brain, "r_p1", mgr, send_timeout_s=0.06))  # type: ignore[arg-type]
        try:
            assert (await ws_brain.client_recv_json())["type"] == "session_state"
            assert (await ws_slow_brain.client_recv_json())["type"] == "session_state"

            # Seed one frame
            pkt = build_stereo_packet(
                robot_id="r_p1",
                frame_id=1,
                device_ts_ms=2000,
                left_bgr=left,
                right_bgr=right,
                doa_deg=0.0,
                doa_confidence=0.9,
                vad_active=True,
            )
            await ws_robot.client_send_bytes(pack_stereo_packet_to_ws_binary(pkt))
            assert (await ws_robot.client_recv_json())["type"] == "gaze_target"
            assert (await ws_brain.client_recv_json())["type"] == "gaze_summary"
            # Wait for 80ms async_frame VLM to push to healthy Brain while slow Brain times out cleanly (< 0.35s)
            t_fb0 = time.perf_counter()
            b_fb = await ws_brain.client_recv_json(timeout_s=1.0)
            assert b_fb["type"] == "vision_feedback"
            r_fb = await ws_robot.client_recv_json(timeout_s=1.0)
            assert r_fb["type"] == "vision_feedback"
            assert (time.perf_counter() - t_fb0) < 0.50

            # 1. Robot sends slow 80ms ask_vision; while in-flight, Brain sends look_at -> Robot MUST still receive it!
            await ws_robot.client_send_json(
                {
                    "type": "directive",
                    "payload": {"request_id": "rob_ask_1", "action": "ask_vision", "question": "桌上有什么", "ts_ms": 2100},
                }
            )
            await asyncio.sleep(0.01)
            await ws_brain.client_send_json(
                {
                    "type": "directive",
                    "payload": {"request_id": "brain_look_1", "action": "look_at", "target_name": "王小明", "ts_ms": 2110},
                }
            )
            got_robot = [await ws_robot.client_recv_json(timeout_s=1.0), await ws_robot.client_recv_json(timeout_s=1.0)]
            r_types = {m["type"]: m for m in got_robot}
            assert "gaze_target" in r_types
            assert r_types["gaze_target"]["gaze_target"]["request_id"] == "brain_look_1"
            assert "directive_result" in r_types
            assert r_types["directive_result"]["result"]["request_id"] == "rob_ask_1"

            # Drain Brain messages from above (look_at gaze_summary + directive_result + robot's ask_vision broadcast)
            for _ in range(3):
                await ws_brain.client_recv_json(timeout_s=1.0)

            # 2. Brain sends its OWN ask_vision -> Brain gets directive_result ONCE (no duplicate vision_feedback),
            # while Robot still receives vision_feedback(source="directive")!
            await ws_brain.client_send_json(
                {
                    "type": "directive",
                    "payload": {"request_id": "brain_ask_2", "action": "ask_vision", "question": "杯子颜色", "ts_ms": 2200},
                }
            )
            b_ask = await ws_brain.client_recv_json(timeout_s=1.0)
            assert b_ask["type"] == "directive_result"
            assert b_ask["result"]["request_id"] == "brain_ask_2"
            # Verify NO duplicate vision_feedback queued for Brain
            await ws_brain.client_send_json({"type": "ping", "ts_ms": 77})
            assert (await ws_brain.client_recv_json(timeout_s=1.0))["type"] == "pong"

            r_dir_fb = await ws_robot.client_recv_json(timeout_s=1.0)
            assert r_dir_fb["type"] == "vision_feedback" and r_dir_fb["source"] == "directive"
        finally:
            await ws_robot.client_disconnect()
            await ws_brain.client_disconnect()
            await ws_slow_brain.client_disconnect()
            await asyncio.gather(t_robot, t_brain, t_slow)

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())
