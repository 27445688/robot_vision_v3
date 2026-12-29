"""Offline cross-platform unit tests for Stage B:
  1. EdgeVisionWsClient auto-reconnect, Bearer auth, graceful disconnect frame drop, heartbeat recovery
  2. StereoCameraStreamer (edge_sender/uvc_camera.py) SxS streaming & USB reopen recovery
  3. scripts/watchdog_5090.py RotatingLogWriter & WatchdogSupervisor state machine
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np
import pytest

from edge_sender.stereo_sxs import build_stereo_packet, pack_sxs_stereo
from edge_sender.uvc_camera import OpenCvUvcSource, StereoCameraStreamer, _parse_cam_index, fit
from edge_sender.ws_client import EdgeVisionWsClient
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
from vision_v3.contracts.messages import EmbeddedTelemetry
from vision_v3.gateway.ws_protocol import handle_robot_websocket
from vision_v3.session.manager import SessionManager


def _load_watchdog_module():
    mod_path = Path(__file__).resolve().parent.parent / "scripts" / "watchdog_5090.py"
    spec = importlib.util.spec_from_file_location("watchdog_5090", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["watchdog_5090"] = mod
    spec.loader.exec_module(mod)
    return mod


class _InMemoryWebSocket:
    def __init__(self, *, headers: dict[str, str] | None = None) -> None:
        self._in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.headers: dict[str, str] = dict(headers or {})
        self.query_params: dict[str, str] = {}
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

    async def client_disconnect(self) -> None:
        self.closed = True
        await self._in_q.put({"type": "websocket.disconnect", "code": 1000})


class _ClientSideRobotWsAdapter:
    """Bridges EdgeVisionWsClient (both binary & text frames) to _InMemoryWebSocket."""

    def __init__(self, server_ws: _InMemoryWebSocket) -> None:
        self._srv = server_ws
        self._closed = False

    async def send(self, data: str | bytes) -> None:
        if self._closed or self._srv.closed:
            raise ConnectionError("socket closed")
        if isinstance(data, bytes):
            await self._srv._in_q.put({"type": "websocket.receive", "bytes": data})
        else:
            await self._srv._in_q.put({"type": "websocket.receive", "text": data})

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
                item = await asyncio.wait_for(self._srv._out_q.get(), timeout=0.04)
            except asyncio.TimeoutError:
                if self._srv.closed:
                    raise StopAsyncIteration
                continue
            return json.dumps(item, ensure_ascii=False)


def _make_manager(tmp_path: Path) -> SessionManager:
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool={"stereo_depth": StereoDepthPoolConfig(target_hz=4.0, async_stereo=True)},
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=True),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    cal = LiveCalibrationStore(
        HostCalibrationConfig(
            identity=IdentityThresholds(face_min_votes=1, face_vote_window=2),
        )
    )
    return SessionManager(srv, calibration_store=cal)


def test_edge_client_auth_reconnect_and_disconnect_frame_drop(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VISION_V3_API_TOKEN", "edge-secret-token")
    mgr = _make_manager(tmp_path)
    left = np.full((180, 240, 3), 120, dtype=np.uint8)
    right = np.full((180, 240, 3), 120, dtype=np.uint8)

    opened_servers: list[_InMemoryWebSocket] = []
    server_tasks: list[asyncio.Task[Any]] = []
    seen_kwargs: list[dict[str, Any]] = []

    async def _connector(url: str, kwargs: dict[str, Any]) -> _ClientSideRobotWsAdapter:
        seen_kwargs.append(dict(kwargs))
        srv_ws = _InMemoryWebSocket(headers=dict(kwargs.get("additional_headers") or {}))
        opened_servers.append(srv_ws)
        server_tasks.append(
            asyncio.create_task(handle_robot_websocket(srv_ws, "edge_recon", mgr))  # type: ignore[arg-type]
        )
        return _ClientSideRobotWsAdapter(srv_ws)

    async def _run() -> None:
        gazes: list[dict[str, Any]] = []
        client = EdgeVisionWsClient(
            "ws://127.0.0.1:8780",
            "edge_recon",
            auth_token="edge-secret-token",
            auto_reconnect=True,
            reconnect_min_s=0.05,
            reconnect_max_s=0.15,
            on_gaze=gazes.append,
            connector=_connector,
        )
        try:
            async with client:
                assert seen_kwargs[0]["additional_headers"]["Authorization"] == "Bearer edge-secret-token"
                assert seen_kwargs[0]["proxy"] is None
                assert await client.ping(timeout_s=2.0) is not None

                pkt1 = build_stereo_packet(
                    robot_id="edge_recon", frame_id=1, device_ts_ms=1000, left_bgr=left, right_bgr=right
                )
                assert await client.send_stereo_packet(pkt1) is True
                await asyncio.sleep(0.12)
                assert client.stats.gaze_received >= 1
                assert len(gazes) >= 1

                # Force server drop -> wait until client observes disconnect, then verify graceful drop
                await opened_servers[0].client_disconnect()
                deadline_dc = asyncio.get_running_loop().time() + 1.0
                while client.connected and asyncio.get_running_loop().time() < deadline_dc:
                    await asyncio.sleep(0.01)
                assert not client.connected
                pkt_drop = build_stereo_packet(
                    robot_id="edge_recon", frame_id=2, device_ts_ms=1050, left_bgr=left, right_bgr=right
                )
                assert await client.send_stereo_packet(pkt_drop, drop_if_disconnected=True) is False
                assert client.stats.frames_dropped_disconnected >= 1

                # Wait for auto-reconnect
                assert await client.wait_connected(timeout_s=2.0) is True
                assert client.stats.reconnect_count >= 1
                assert client.stats.connect_count >= 2

                pkt3 = build_stereo_packet(
                    robot_id="edge_recon", frame_id=3, device_ts_ms=1200, left_bgr=left, right_bgr=right
                )
                assert await client.send_stereo_packet(pkt3) is True
                await asyncio.sleep(0.12)
                assert client.stats.gaze_received >= 2
                assert await client.ping(timeout_s=2.0) is not None
        finally:
            for s in opened_servers:
                await s.client_disconnect()
            if server_tasks:
                await asyncio.gather(*server_tasks, return_exceptions=True)

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


class _HeartbeatDummySocket:
    """Fake socket: first connection ignores ping (simulating half-open TCP); second replies pong."""

    def __init__(self, *, reply_pong: bool) -> None:
        self.reply_pong = reply_pong
        self._out: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False

    async def send(self, data: str | bytes) -> None:
        if self.closed:
            raise ConnectionError("closed")
        if isinstance(data, str):
            msg = json.loads(data)
            if msg.get("type") == "ping" and self.reply_pong:
                await self._out.put(json.dumps({"type": "pong", "ts_ms": msg.get("ts_ms", 0)}))

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._out.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._out.get()
        if item is None:
            raise StopAsyncIteration
        return item


def test_edge_client_heartbeat_timeout_triggers_reconnect() -> None:
    sockets: list[_HeartbeatDummySocket] = []

    async def _connector(_url: str, _kwargs: dict[str, Any]) -> _HeartbeatDummySocket:
        # 1st socket is silent (wedged), 2nd socket answers pong
        sock = _HeartbeatDummySocket(reply_pong=len(sockets) >= 1)
        sockets.append(sock)
        return sock

    async def _run() -> None:
        client = EdgeVisionWsClient(
            "ws://127.0.0.1:8780",
            "edge_hb",
            auto_reconnect=True,
            reconnect_min_s=0.03,
            reconnect_max_s=0.1,
            heartbeat_interval_s=0.07,
            connector=_connector,
        )
        async with client:
            # Wait for heartbeat loop to detect missing pong on socket #0, close it, and reconnect to socket #1
            deadline = asyncio.get_running_loop().time() + 2.0
            while client.stats.reconnect_count < 1 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.03)
            assert sockets[0].closed is True
            assert client.stats.reconnect_count >= 1
            assert await client.wait_connected(timeout_s=1.0) is True
            rtt = await client.ping(timeout_s=1.0)
            assert rtt is not None and rtt >= 0.0

    asyncio.run(_run())


class _FlakySyntheticCamera:
    """Delivers 2 valid SxS frames, then 2 None + 1 exception to force reopen, then 2 valid frames."""

    def __init__(self) -> None:
        left = np.full((180, 240, 3), 115, dtype=np.uint8)
        right = np.full((180, 240, 3), 115, dtype=np.uint8)
        self._sxs = pack_sxs_stereo(left, right)
        self.open_calls = 0
        self.close_calls = 0
        self._step = 0

    def open(self) -> None:
        self.open_calls += 1

    def read_frame(self) -> tuple[np.ndarray, Literal["sxs", "mono"]] | None:
        idx = self._step
        self._step += 1
        if idx in (2, 3):
            return None
        if idx == 4:
            raise RuntimeError("simulated USB UVC stall")
        return self._sxs.copy(), "sxs"

    def close(self) -> None:
        self.close_calls += 1


def test_stereo_camera_streamer_sxs_and_usb_reopen_recovery(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    opened_servers: list[_InMemoryWebSocket] = []
    server_tasks: list[asyncio.Task[Any]] = []

    async def _connector(_url: str, _kwargs: dict[str, Any]) -> _ClientSideRobotWsAdapter:
        srv_ws = _InMemoryWebSocket()
        opened_servers.append(srv_ws)
        server_tasks.append(
            asyncio.create_task(handle_robot_websocket(srv_ws, "edge_uvc", mgr))  # type: ignore[arg-type]
        )
        return _ClientSideRobotWsAdapter(srv_ws)

    async def _run() -> None:
        cam = _FlakySyntheticCamera()
        async with EdgeVisionWsClient("ws://127.0.0.1:8780", "edge_uvc", connector=_connector) as client:
            streamer = StereoCameraStreamer(
                cam,
                client,
                target_fps=40.0,
                telemetry_provider=lambda ts: EmbeddedTelemetry(
                    robot_id="edge_uvc",
                    device_ts_ms=ts,
                    neck_yaw_deg=12.5,
                    neck_pitch_deg=-3.0,
                    doa_deg=10.0,
                    doa_confidence=0.9,
                    vad_active=True,
                ),
                max_consecutive_read_errors=3,
                reopen_delay_s=0.05,
            )
            rep = await streamer.run(max_frames=4)
            await asyncio.sleep(0.12)
            assert rep.frames_captured == 4
            assert rep.frames_sent == 4
            assert rep.camera_read_failures == 3
            assert rep.camera_reopens == 1
            assert cam.open_calls == 2
            assert cam.close_calls == 2
            assert client.stats.gaze_received >= 4

            # Verify frames & telemetry arrived in session
            st = mgr.get_or_create("edge_uvc").state_snapshot()
            assert st["frames_processed"] == 4

        for s in opened_servers:
            await s.client_disconnect()
        if server_tasks:
            await asyncio.gather(*server_tasks, return_exceptions=True)

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_uvc_source_helpers() -> None:
    assert _parse_cam_index("0") == 0
    assert _parse_cam_index("2") == 2
    assert _parse_cam_index("/dev/video2") == "/dev/video2"

    src = OpenCvUvcSource(camera_index=0, right_camera_index=None, layout="dual")
    with pytest.raises(ValueError, match="right_camera_index"):
        src.open()


def test_pictures_keep_their_proportions(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    for (width, height), sent in {
        (1280, 720): (1280, 720),
        (1920, 1080): (1280, 720),
        (640, 480): (640, 480),  # not blown up: that adds nothing but traffic
        (1600, 1200): (960, 720),
        (1080, 1920): (720, 1280),  # filmed upright
        (853, 480): (852, 480),
    }.items():
        picture = fit(np.zeros((height, width, 3), np.uint8), 1280, 720)
        assert picture.shape[1::-1] == sent, (width, height)

    video = tmp_path / "upright.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (480, 640))
    for _ in range(2):
        writer.write(np.zeros((640, 480, 3), np.uint8))
    writer.release()
    for layout, size in (("mono", (480, 640)), ("sxs", (1280, 480))):  # a stereo pair has to fit its calibration
        camera = OpenCvUvcSource(camera_index=str(video), layout=layout, width=1280, height=480)
        frame, _ = camera.read_frame()
        camera.close()
        assert frame.shape[1::-1] == size, layout


def test_watchdog_rotating_log_writer_and_health_url_resolution(tmp_path: Path) -> None:
    wd = _load_watchdog_module()

    log_path = tmp_path / "logs" / "service.log"
    writer = wd.RotatingLogWriter(log_path, max_bytes=256, backup_count=2)
    try:
        for i in range(30):
            writer.write_line(f"line-{i:02d}-" + ("x" * 30), timestamp=False)
    finally:
        writer.close()

    assert log_path.exists()
    assert log_path.with_name("service.log.1").exists()
    assert log_path.with_name("service.log.2").exists()
    assert not log_path.with_name("service.log.3").exists()
    assert "line-29-" in log_path.read_text(encoding="utf-8")

    repo_root = Path(__file__).resolve().parent.parent
    q_url, v_url = wd.resolve_health_urls(repo_root / "config" / "server.5090_full_gpu.json")
    assert q_url == "http://127.0.0.1:8888/health"
    assert v_url == "http://127.0.0.1:8780/health"


class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.stdout = None
        self._rc: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self._rc

    def crash(self, rc: int = 1) -> None:
        self._rc = rc


def test_watchdog_supervisor_adoption_dependency_backoff_and_takeover(tmp_path: Path) -> None:
    wd = _load_watchdog_module()

    now = [100.0]
    health: dict[str, bool] = {
        "http://127.0.0.1:8888/health": True,   # Qwen4 already externally running
        "http://127.0.0.1:8780/health": False,  # Vision V3 not yet started
    }
    spawned: list[tuple[str, _FakeProc]] = []
    terminated: list[int] = []
    next_pid = [1000]

    def _probe(url: str) -> tuple[bool, str]:
        ok = health[url]
        return ok, ("HTTP 200" if ok else "ConnectionRefused")

    def _spawn(spec: Any) -> _FakeProc:
        next_pid[0] += 1
        p = _FakeProc(next_pid[0])
        spawned.append((spec.name, p))
        return p

    def _terminate(proc: _FakeProc) -> None:
        proc.terminated = True
        proc._rc = -9
        terminated.append(proc.pid)

    specs = [
        wd.ServiceSpec(
            name="qwen4",
            cmd=["fake_qwen4"],
            cwd=tmp_path,
            health_url="http://127.0.0.1:8888/health",
            startup_grace_s=20.0,
            failure_threshold=2,
            backoff_min_s=3.0,
            backoff_max_s=12.0,
        ),
        wd.ServiceSpec(
            name="vision_v3",
            cmd=["fake_vision"],
            cwd=tmp_path,
            health_url="http://127.0.0.1:8780/health",
            depends_on="qwen4",
            startup_grace_s=15.0,
            failure_threshold=2,
            backoff_min_s=2.0,
            backoff_max_s=10.0,
        ),
    ]

    sup = wd.WatchdogSupervisor(
        specs,
        log_dir=tmp_path / "wd_logs",
        probe_fn=_probe,
        spawn_fn=_spawn,
        terminate_fn=_terminate,
        clock_fn=lambda: now[0],
        echo_stdout=False,
    )

    try:
        # Tick 1: qwen4 is adopted (NOT double-spawned), vision_v3 starts immediately since qwen4 is healthy
        sup.step()
        assert sup.states["qwen4"].external is True
        assert sup.states["qwen4"].spawn_count == 0
        assert sup.states["qwen4"].adopted_count == 1
        assert sup.states["vision_v3"].spawn_count == 1
        v_proc_1 = sup.states["vision_v3"].proc
        assert v_proc_1 is not None

        # Tick 2: vision_v3 reports healthy
        now[0] += 3.0
        health["http://127.0.0.1:8780/health"] = True
        sup.step()
        assert sup.states["vision_v3"].healthy is True

        # Tick 3: vision_v3 crashes -> schedules restart after 2.0s backoff
        v_proc_1.crash(rc=137)
        health["http://127.0.0.1:8780/health"] = False
        now[0] += 1.0
        sup.step()
        assert sup.states["vision_v3"].proc is None
        assert sup.states["vision_v3"].restart_count == 1

        # Too early (only +1.0s < 2.0s backoff) -> must NOT respawn yet
        now[0] += 1.0
        sup.step()
        assert sup.states["vision_v3"].spawn_count == 1

        # After backoff expires (+1.5s => 2.5s total) -> respawns vision_v3
        now[0] += 1.5
        sup.step()
        assert sup.states["vision_v3"].spawn_count == 2
        v_proc_2 = sup.states["vision_v3"].proc
        assert v_proc_2 is not None

        # Becomes healthy, then wedges (health fails 2 consecutive ticks -> terminated!)
        now[0] += 2.0
        health["http://127.0.0.1:8780/health"] = True
        sup.step()
        assert sup.states["vision_v3"].healthy is True

        health["http://127.0.0.1:8780/health"] = False
        now[0] += 3.0
        sup.step()
        assert v_proc_2.terminated is False  # failure 1/2
        now[0] += 3.0
        sup.step()
        assert v_proc_2.terminated is True   # failure 2/2 -> killed & scheduled
        assert v_proc_2.pid in terminated
        assert sup.states["vision_v3"].proc is None
        assert sup.states["vision_v3"].restart_count == 2

        # External qwen4 dies (2 consecutive probe failures) -> watchdog takes over and spawns qwen4
        health["http://127.0.0.1:8888/health"] = False
        now[0] += 3.0
        sup.step()
        assert sup.states["qwen4"].external is True   # failure 1/2
        now[0] += 3.0
        sup.step()
        assert sup.states["qwen4"].external is False  # takeover triggered
        now[0] += 1.0
        sup.step()
        assert sup.states["qwen4"].spawn_count == 1
        q_proc = sup.states["qwen4"].proc
        assert q_proc is not None
    finally:
        sup.shutdown()

    # Owned qwen4 process terminated cleanly on shutdown
    assert q_proc.terminated is True
    assert (tmp_path / "wd_logs" / "watchdog.log").exists()
