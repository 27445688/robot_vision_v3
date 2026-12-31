"""The brain on another machine: a link that stalls, a link that costs, and strangers on the same port."""

from __future__ import annotations

import asyncio
import base64
import gc
import importlib.util
import json
import ssl
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vision_v3.__main__ import main
from vision_v3.config import (
    GalleryConfig,
    GpuPoolConfig,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.core.types import StereoFrame
from vision_v3.gateway.http_api import create_app
from vision_v3.gateway.tls import tls_files
from vision_v3.gateway.ws_protocol import _receive, handle_brain_websocket, handle_robot_websocket
from vision_v3.session.manager import SessionManager


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VISION_V3_API_TOKEN", raising=False)
    monkeypatch.delenv("VISION_V3_TLS_DIR", raising=False)
    made = SessionManager(
        ServerConfig(
            service=ServiceConfig(clock_log_path=None),
            gpu_pool=GpuPoolConfig(stereo_depth=StereoDepthPoolConfig(backend="disabled")),
            semantic_vlm=SemanticVlmConfig(provider="fake"),
            gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
        )
    )
    yield made
    made.close()


class _Socket:
    """The server's end of a connection; ``stalls`` is the type of the message that does not get through."""

    def __init__(self, stalls: str = "", **query_params: str) -> None:
        self.stalls, self.headers, self.query_params = stalls, {}, query_params
        self.sent: list[dict[str, Any]] = []
        self.said: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def accept(self) -> None: ...

    async def receive(self) -> dict[str, Any]:
        return await self.said.get()

    async def send_json(self, message: dict[str, Any]) -> None:
        if message["type"] == self.stalls:
            self.stalls = ""  # only this once: afterwards the link is as good as before
            await asyncio.sleep(60)
        self.sent.append(message)

    def says(self, **message: Any) -> None:
        self.said.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    def leaves(self) -> None:
        self.said.put_nowait({"type": "websocket.disconnect"})


@pytest.mark.parametrize("handle", [handle_brain_websocket, handle_robot_websocket])
def test_a_connection_that_lost_a_message_is_ended_and_does_not_go_on_in_silence(manager, handle) -> None:
    async def run() -> None:
        socket = _Socket(stalls="pong")
        serving = asyncio.create_task(handle(socket, "r", manager, send_timeout_s=0.05))
        socket.says(type="ping")
        await asyncio.wait_for(serving, 1.0)
        session = manager.get_or_create("r")
        assert session._gaze_listeners == [] and session._feedback_listeners == []

        # One that is well stays open, whatever is wrong with a single message
        socket = _Socket()
        serving = asyncio.create_task(handle(socket, "r", manager, send_timeout_s=0.05))
        socket.said.put_nowait({"type": "websocket.receive", "text": "not json"})
        socket.says(type="ping")
        await asyncio.sleep(0.05)
        assert [m["type"] for m in socket.sent if m["type"] in ("error", "pong")] == ["error", "pong"]
        socket.leaves()
        await asyncio.wait_for(serving, 1.0)

    asyncio.run(run())


def test_nothing_is_left_behind_when_a_connection_is_given_up(caplog) -> None:
    class Breaks:
        """Fails in its own way when nobody waits for its next message any more."""

        reading = False

        async def receive(self) -> dict[str, Any]:
            self.reading = True
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                raise RuntimeError("the socket is gone") from None
            finally:
                self.reading = False
            return {}

    async def run() -> None:
        socket, lost = Breaks(), asyncio.Event()
        asyncio.get_running_loop().call_later(0.01, lost.set)
        assert await _receive(socket, lost) == {"type": "websocket.disconnect"}
        assert not socket.reading and asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())
    gc.collect()  # this is when asyncio complains about an error that nobody asked for
    assert "never retrieved" not in caplog.text


def test_the_brain_may_ask_for_fewer_positions_and_still_gets_the_newest(manager) -> None:
    async def run() -> None:
        few, all_, odd = _Socket(gaze_hz="10"), _Socket(), _Socket(gaze_hz="many")
        serving = [asyncio.create_task(handle_brain_websocket(s, "r", manager)) for s in (few, all_, odd)]
        await asyncio.sleep(0)
        session, picture = manager.get_or_create("r"), np.full((240, 320, 3), 110, np.uint8)

        def frames(socket: _Socket) -> list[int]:
            return [m["frame_id"] for m in socket.sent if m["type"] == "gaze_target"]

        async def shown(number: int, *sockets: _Socket) -> None:
            async with asyncio.timeout(5):
                while any(frames(socket)[-1:] != [number] for socket in sockets):
                    await asyncio.sleep(0.002)

        started = time.monotonic()
        for number in range(1, 31):
            await session.process_frame(StereoFrame("r", number, number * 100, number * 100, picture))
            await shown(number, all_, odd)
        await shown(30, few)
        assert len(frames(few)) <= (time.monotonic() - started) * 10 + 1
        assert frames(all_) == frames(odd) == list(range(1, 31))
        for socket in (few, all_, odd):
            socket.leaves()
        await asyncio.gather(*serving)

    asyncio.run(run())


# ---- encryption --------------------------------------------------------------------------------------
def _watchdog():
    path = Path(__file__).resolve().parent.parent / "scripts" / "watchdog_5090.py"
    spec = importlib.util.spec_from_file_location("watchdog_5090_tls", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _made_for(host: str, folder: Path, capsys, *more: str) -> dict[str, str]:
    """What make-cert prints, as settings."""
    pytest.importorskip("cryptography")
    assert main(["make-cert", host, "--dir", str(folder), *more]) == 0
    lines = capsys.readouterr().out.replace('set "', "").replace('"', "").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def test_a_brain_that_was_given_the_certificate_connects_and_nobody_else(manager, tmp_path, monkeypatch, capsys):
    uvicorn, client = pytest.importorskip("uvicorn"), pytest.importorskip("websockets.sync.client")
    made = _made_for("127.0.0.1", tmp_path / "tls", capsys)
    assert made["ANNIE_VISION_V3_URL"] == "wss://127.0.0.1:8780"
    assert made["ANNIE_VISION_V3_TOKEN"] == made["VISION_V3_API_TOKEN"] and len(made["VISION_V3_API_TOKEN"]) == 64
    for name in ("VISION_V3_API_TOKEN", "VISION_V3_TLS_DIR"):
        monkeypatch.setenv(name, made[name])
    certificate, key = tls_files()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(manager), host="127.0.0.1", port=0, ssl_certfile=certificate, ssl_keyfile=key, log_level="error"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        until = time.monotonic() + 10
        while not server.started and time.monotonic() < until:
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        url = f"wss://127.0.0.1:{port}/ws/v3/brain/r"
        headers = {"Authorization": f"Bearer {made['VISION_V3_API_TOKEN']}"}
        trusting = ssl.create_default_context(cadata=base64.b64decode(made["ANNIE_VISION_V3_CERT"]))
        with client.connect(url, ssl=trusting, additional_headers=headers, proxy=None) as socket:
            assert json.loads(socket.recv())["type"] == "session_state"
        with pytest.raises(ssl.SSLCertVerificationError):
            client.connect(url, ssl=ssl.create_default_context(), additional_headers=headers, proxy=None)
        with pytest.raises(Exception, match="403"):
            client.connect(url, ssl=trusting, proxy=None)

        watchdog = _watchdog()
        config = Path(__file__).resolve().parent.parent / "config" / "server.json"
        assert watchdog.resolve_health_urls(config)[1] == "https://127.0.0.1:8780/health"
        assert watchdog.probe_http_health(f"https://127.0.0.1:{port}/health") == (True, "HTTP 200")
    finally:
        server.should_exit = True
        thread.join(10)


def test_what_is_printed_stays_the_same_until_a_new_certificate_is_asked_for(tmp_path, monkeypatch, capsys) -> None:
    """Half of it may be pasted today and the other half from a second run tomorrow."""
    monkeypatch.delenv("VISION_V3_API_TOKEN", raising=False)
    folder = tmp_path / "tls"
    first = _made_for("203.0.113.7", folder, capsys)
    assert _made_for("203.0.113.7", folder, capsys) == first
    renewed = _made_for("203.0.113.7", folder, capsys, "--renew")
    assert all(renewed[name] != first[name] for name in ("ANNIE_VISION_V3_CERT", "ANNIE_VISION_V3_TOKEN"))
    monkeypatch.setenv("VISION_V3_API_TOKEN", "in-use-already")
    assert _made_for("203.0.113.7", folder, capsys)["ANNIE_VISION_V3_TOKEN"] == "in-use-already"


def test_encryption_that_was_asked_for_is_never_left_out(tmp_path) -> None:
    assert tls_files({}) is None and tls_files({"VISION_V3_TLS_DIR": " "}) is None
    with pytest.raises(RuntimeError, match="cert.pem and no .*key.pem"):
        tls_files({"VISION_V3_TLS_DIR": str(tmp_path)})


def test_serving_without_a_token_is_pointed_out(tmp_path, monkeypatch, capsys) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    served: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda _app, **options: served.append(options))
    monkeypatch.chdir(tmp_path)
    config = Path(__file__).resolve().parent.parent / "config"
    serve = ["serve", *(f"--{n}={config / f}" for n, f in (
        ("server", "server.json"), ("calibration", "calibration.json"), ("robots", "robots.example.json")))]
    monkeypatch.delenv("VISION_V3_TLS_DIR", raising=False)
    monkeypatch.delenv("VISION_V3_API_TOKEN", raising=False)
    assert main(serve) == 0 and "No VISION_V3_API_TOKEN" in capsys.readouterr().err
    monkeypatch.setenv("VISION_V3_API_TOKEN", "x")
    for name in ("cert.pem", "key.pem"):
        (tmp_path / name).write_text("")
    monkeypatch.setenv("VISION_V3_TLS_DIR", str(tmp_path))
    assert main(serve) == 0 and capsys.readouterr().err == ""
    assert served[0]["ssl_certfile"] is None and served[1]["ssl_certfile"] == tmp_path / "cert.pem"
