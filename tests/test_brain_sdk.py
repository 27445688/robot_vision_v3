"""Offline unit tests for lightweight BrainVisionWsClient (typed APIs, auth, auto-reconnect)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from brain_sdk import BrainVisionWsClient
from edge_sender.stereo_sxs import build_stereo_packet
from vision_v3.config import (
    GalleryConfig,
    HostCalibrationConfig,
    IdentityThresholds,
    LiveCalibrationStore,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.gateway.http_api import create_app
from vision_v3.gateway.ws_protocol import handle_brain_websocket, handle_robot_websocket, pack_ws_binary_frame
from vision_v3.session.manager import SessionManager


class _InMemoryWebSocket:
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

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.closed = True
        await self._in_q.put({"type": "websocket.disconnect", "code": code})

    async def receive(self) -> dict[str, Any]:
        return await self._in_q.get()

    async def send_json(self, data: dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("socket closed")
        await self._out_q.put(data)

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
        gpu_pool={"stereo_depth": StereoDepthPoolConfig(target_hz=4.0, async_stereo=True)},
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=async_semantic),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    cal = LiveCalibrationStore(
        HostCalibrationConfig(
            identity=IdentityThresholds(face_min_votes=1, face_vote_window=2),
        )
    )
    mgr = SessionManager(srv, calibration_store=cal)
    return create_app(mgr), mgr


class _ClientSideWsAdapter:
    """Bridges ``BrainVisionWsClient`` to an in-memory ``_InMemoryWebSocket`` server double."""

    def __init__(self, server_ws: _InMemoryWebSocket) -> None:
        self._srv = server_ws
        self._closed = False

    async def send(self, text: str) -> None:
        if self._closed or self._srv.closed:
            raise ConnectionError("socket closed")
        await self._srv._in_q.put({"type": "websocket.receive", "text": text})

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._srv.client_disconnect()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        while True:
            if self._closed:
                raise StopAsyncIteration
            try:
                item = await asyncio.wait_for(self._srv._out_q.get(), timeout=0.05)
            except asyncio.TimeoutError:
                if self._srv.closed:
                    raise StopAsyncIteration
                continue
            return json.dumps(item, ensure_ascii=False)


def test_brain_sdk_arguments_reach_the_wire(monkeypatch) -> None:
    """The contracts ignore fields they do not know, so a wrong name would be lost without an error."""
    sent: list[dict[str, Any]] = []

    async def capture(message: dict[str, Any]) -> None:
        sent.append(message["payload"])

    async def run() -> None:
        brain = BrainVisionWsClient("ws://127.0.0.1:8780", "robot_sdk")
        monkeypatch.setattr(brain, "_send_json", capture)
        await brain.send_asr(
            "你看这个", speech_started_ago_ms=2900, speech_ended_ago_ms=210, speaker_name="王小明", speaker_confidence=0.8
        )
        await brain.ask_vision("左边有什么", fresh_frame=True)

    asyncio.run(run())
    asr, question = sent
    assert (asr["speech_started_ago_ms"], asr["speech_ended_ago_ms"]) == (2900, 210)
    assert (asr["speaker_name"], asr["speaker_confidence"]) == ("王小明", 0.8)
    assert question["fresh_frame"] is True


def test_brain_sdk_typed_commands_auth_callbacks_and_auto_reconnect(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VISION_V3_API_TOKEN", "brain-sdk-secret")
    _app, mgr = _make_test_app(tmp_path, async_semantic=True)
    face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
    mgr.faces.remember_photos("default", "王小明", [face_img, face_img])
    left = np.full((240, 320, 3), 120, dtype=np.uint8)
    right = np.full((240, 320, 3), 120, dtype=np.uint8)

    server_tasks: list[asyncio.Task[Any]] = []
    opened_servers: list[_InMemoryWebSocket] = []
    seen_connect_kwargs: list[dict[str, Any]] = []

    async def _fake_connector(url: str, kwargs: dict[str, Any]) -> _ClientSideWsAdapter:
        seen_connect_kwargs.append(dict(kwargs))
        parsed = urlparse(url)
        qparams = {k: v[0] for k, v in parse_qs(parsed.query).items() if v}
        headers = dict(kwargs.get("additional_headers") or {})
        srv_ws = _InMemoryWebSocket(headers=headers, query_params=qparams)
        opened_servers.append(srv_ws)
        server_tasks.append(
            asyncio.create_task(handle_brain_websocket(srv_ws, "robot_sdk", mgr))  # type: ignore[arg-type]
        )
        return _ClientSideWsAdapter(srv_ws)

    async def _run() -> None:
        feedbacks: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        positions: list[dict[str, Any]] = []
        states: list[dict[str, Any]] = []

        # Connect a Robot WS to feed a live frame into robot_sdk
        ws_robot = _InMemoryWebSocket(headers={"Authorization": "Bearer brain-sdk-secret"})
        t_robot = asyncio.create_task(handle_robot_websocket(ws_robot, "robot_sdk", mgr))  # type: ignore[arg-type]

        brain = BrainVisionWsClient(
            "ws://127.0.0.1:8780",
            "robot_sdk",
            auth_token="brain-sdk-secret",
            gaze_summary_hz=4.0,
            auto_reconnect=True,
            reconnect_min_s=0.03,
            reconnect_max_s=0.1,
            on_feedback=feedbacks.append,
            on_gaze_summary=summaries.append,
            on_positions=positions.append,
            on_session_state=states.append,
            connector=_fake_connector,
        )
        try:
            assert brain.endpoint_url == "ws://127.0.0.1:8780/ws/v3/brain/robot_sdk?gaze_summary_hz=4"
            async with brain:
                assert seen_connect_kwargs[0]["additional_headers"]["Authorization"] == "Bearer brain-sdk-secret"
                assert seen_connect_kwargs[0]["proxy"] is None

                rtt = await brain.ping(timeout_s=2.0)
                assert rtt is not None and rtt >= 0.0

                # Push a frame from Robot -> Brain SDK receives gaze_summary + async vision_feedback
                pkt = build_stereo_packet(
                    robot_id="robot_sdk",
                    frame_id=1,
                    device_ts_ms=2000,
                    left_bgr=left,
                    right_bgr=right,
                    doa_deg=0.0,
                    doa_confidence=0.95,
                    vad_active=True,
                )
                await ws_robot.client_send_bytes(pack_ws_binary_frame(pkt.meta, _jpeg_bytes(pkt.sxs_bgr), telemetry=pkt.telemetry))
                await ws_robot.client_recv_json(timeout_s=2.0)
                await ws_robot.client_recv_json(timeout_s=2.0)
                await asyncio.sleep(0.08)
                assert brain.stats.gaze_summary_received >= 1
                assert brain.stats.feedback_received >= 1
                assert len(summaries) >= 1 and len(feedbacks) >= 1
                assert positions[0]["gaze_target"]["people"][0]["body_box"] is not None

                # Strongly-typed directives with awaitable response futures
                look_res = await brain.look_at(target_name="王小明", wait_timeout_s=2.0)
                assert look_res is not None and look_res["result"]["ok"] is True
                assert look_res["result"]["gaze_target"]["mode"] == "directive"

                ask_res = await brain.ask_vision("桌上有什么", wait_timeout_s=2.0)
                assert ask_res is not None and ask_res["result"]["ok"] is True
                assert "feedback" in ask_res["result"]

                rel_res = await brain.release_gaze(wait_timeout_s=2.0)
                assert rel_res is not None and rel_res["result"]["ok"] is True

                st_res = await brain.request_state(wait_timeout_s=2.0)
                assert st_res is not None and st_res["state"]["frames_processed"] == 1

                known = await brain.remember_face("小强")
                assert known is not None and known["result"]["error"] == "already_known"
                people = await brain.list_faces()
                assert people is not None and [p["name"] for p in people["result"]["people"]] == ["王小明"]
                forgotten = await brain.forget_face("王小明")
                assert forgotten is not None and forgotten["result"]["ok"] is True

                utt_id = await brain.send_asr("你看看我手里这个杯子好看吗", ts_ms=2150)
                assert utt_id.startswith("utt_")
                await asyncio.sleep(0.08)
                assert brain.stats.feedback_received >= 2

                # Force server-side drop -> BrainVisionWsClient MUST auto-reconnect cleanly!
                await opened_servers[0].client_disconnect()
                await asyncio.sleep(0.15)
                assert await brain.wait_connected(timeout_s=2.0) is True
                assert brain.stats.reconnect_count >= 1
                assert brain.stats.connect_count >= 2
                assert await brain.ping(timeout_s=2.0) is not None
        finally:
            await ws_robot.client_disconnect()
            await t_robot
            for srv_ws in opened_servers:
                await srv_ws.client_disconnect()
            if server_tasks:
                await asyncio.gather(*server_tasks, return_exceptions=True)

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def _jpeg_bytes(bgr: np.ndarray) -> bytes:
    from edge_sender.ws_client import encode_bgr_to_jpeg

    return encode_bgr_to_jpeg(bgr, quality=80)
