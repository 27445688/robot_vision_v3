"""V3 fetching the picture from LiveKit itself, and what robot and brain then receive.

The LiveKit client is an optional dependency, so these tests bring their own small stand-in.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from edge_sender.ws_client import pack_bgr_frame_to_ws_binary
from test_websocket_gateway import _InMemoryWebSocket
from vision_v3.config import (
    GalleryConfig,
    GpuPoolConfig,
    LiveCameraConfig,
    RobotProfile,
    RobotRegistryConfig,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.contracts.messages import StereoFrameMeta
from vision_v3.core.types import StereoFrame
from vision_v3.gateway.ws_protocol import handle_brain_websocket, handle_robot_websocket
from vision_v3.ingest.livekit_camera import LiveCameras, LiveKitCamera
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient, VlmResponse
from vision_v3.session.manager import SessionManager

VIDEO, AUDIO = 2, 1
RED = (200, 40, 30)  # as red, green, blue


class _Track:
    def __init__(self, kind: int) -> None:
        self.kind = kind
        self.frames: asyncio.Queue[Any] = asyncio.Queue()

    def show(self, rgb: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> None:
        width, height = size
        pixels = np.full((height, width, 3), rgb, np.uint8).tobytes()
        frame = SimpleNamespace(convert=lambda _format: SimpleNamespace(data=pixels, width=width, height=height))
        self.frames.put_nowait(SimpleNamespace(frame=frame))


class _FakeLiveKit:
    """One server with one room: a camera with sound, and somebody else's video."""

    def __init__(self) -> None:
        self.camera = _Track(VIDEO)
        self.subscribed: list[tuple[str, int]] = []
        self.rooms: list[Any] = []
        self.grants: dict[str, Any] = {}
        fake = self

        class Room:
            def __init__(self) -> None:
                self.handlers: dict[str, Any] = {}
                self.remote_participants: dict[str, Any] = {}

            def on(self, event: str, handler: Any) -> None:
                self.handlers[event] = handler

            async def connect(self, url: str, token: str, options: Any) -> None:
                assert (url, token, options.auto_subscribe) == ("ws://livekit.test", "signed", False)
                fake.rooms.append(self)
                for identity, tracks in (("camera-a", (_Track(AUDIO), fake.camera)), ("visitor", (_Track(VIDEO),))):
                    person = SimpleNamespace(identity=identity, track_publications={})
                    for i, track in enumerate(tracks):
                        person.track_publications[i] = self.publication(person, track)
                    self.remote_participants[identity] = person

            def publication(self, person: Any, track: _Track) -> Any:
                def set_subscribed(_wanted: bool) -> None:
                    fake.subscribed.append((person.identity, track.kind))
                    self.handlers["track_subscribed"](track, None, person)

                return SimpleNamespace(kind=track.kind, set_subscribed=set_subscribed)

            async def disconnect(self) -> None:
                self.closed = True

        class VideoStream:
            def __init__(self, track: _Track, capacity: int) -> None:
                assert capacity == 1  # a backlog of old pictures is useless
                self.track = track

            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                return await self.track.frames.get()

            async def aclose(self) -> None:
                pass

        class AccessToken:
            def __init__(self, key: str, secret: str) -> None:
                assert (key, secret) == ("key", "secret")

            def with_identity(self, _identity: str) -> Any:
                return self

            with_ttl = with_identity

            def with_grants(self, grants: dict[str, Any]) -> Any:
                fake.grants = grants
                return self

            def to_jwt(self) -> str:
                return "signed"

        self.rtc = SimpleNamespace(
            Room=Room,
            VideoStream=VideoStream,
            RoomOptions=lambda auto_subscribe: SimpleNamespace(auto_subscribe=auto_subscribe),
            TrackKind=SimpleNamespace(KIND_VIDEO=VIDEO, KIND_AUDIO=AUDIO),
            VideoBufferType=SimpleNamespace(RGB24="rgb24"),
        )
        self.api = SimpleNamespace(AccessToken=AccessToken, VideoGrants=dict)


@pytest.fixture
def livekit(monkeypatch: pytest.MonkeyPatch) -> _FakeLiveKit:
    fake = _FakeLiveKit()
    module = SimpleNamespace(rtc=fake.rtc, api=fake.api, __spec__=SimpleNamespace(name="livekit"))
    monkeypatch.setitem(__import__("sys").modules, "livekit", module)
    monkeypatch.setenv("LIVEKIT_URL", "ws://livekit.test")
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    monkeypatch.setattr("vision_v3.ingest.livekit_camera.RETRY_S", 0.02)
    return fake


class _SlowVlm(FakeVlmClient):
    async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None) -> VlmResponse:
        await asyncio.sleep(0.05)
        answer = {
            "semantic_answer": "杯子是蓝色的",
            "scene_summary": "一个人坐在桌前",
            "emotion": "happy",
            "person_emotions": {"P1": "happy strong"},
        }
        return VlmResponse(text="", structured=answer, model="m", provider="fake", latency_ms=50.0)


@pytest.fixture
def manager(tmp_path: Path):
    config = ServerConfig(
        service=ServiceConfig(clock_log_path=None, auth_token_env=None),
        gpu_pool=GpuPoolConfig(stereo_depth=StereoDepthPoolConfig(backend="disabled")),
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=True),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    robots = {
        "annie-a": RobotProfile(live_camera=LiveCameraConfig(room="room-1", source="camera-a", max_fps=60)),
        "pushes-its-own-frames": RobotProfile(),
    }
    manager = SessionManager(
        config,
        robot_registry=RobotRegistryConfig(robots=robots),
        semantic_service=UnifiedSemanticService(config.semantic_vlm, client=_SlowVlm()),
    )
    yield manager
    manager.close()


async def _until(condition: Any, timeout_s: float = 3.0) -> None:
    async with asyncio.timeout(timeout_s):
        while not condition():
            await asyncio.sleep(0.005)


def test_v3_watches_only_the_configured_camera_and_reconnects(livekit: _FakeLiveKit, manager: SessionManager) -> None:
    async def run() -> None:
        cameras = LiveCameras(manager)
        cameras.start()
        try:
            await _until(lambda: cameras.status()["annie-a"]["state"] == "waiting_for_camera")
            assert livekit.subscribed == [("camera-a", VIDEO)]  # neither its sound nor anybody else's picture
            assert livekit.grants == {
                "room_join": True,
                "room": "room-1",
                "can_publish": False,
                "can_publish_data": False,
                "can_subscribe": True,
                "hidden": True,
            }
            livekit.camera.show(RED)
            await _until(lambda: cameras.status()["annie-a"]["frames"] == 1)
            newest = manager.get_or_create("annie-a").frame_ring.latest()
            assert (newest.frame.width, newest.frame.height) == (320, 240)
            assert tuple(newest.frame.left_bgr[0, 0]) == RED[::-1]
            assert cameras.status()["annie-a"]["state"] == "streaming"
            assert set(cameras.status()) == {"annie-a"}

            livekit.rooms[0].handlers["disconnected"]("server restarted")
            await _until(lambda: len(livekit.rooms) == 2)
            assert livekit.rooms[0].closed
            livekit.camera.show(RED)
            await _until(lambda: cameras.status()["annie-a"]["frames"] == 2)
        finally:
            await cameras.aclose()

    asyncio.run(run())


def test_camera_frame_rate_is_limited(livekit: _FakeLiveKit) -> None:
    seen: list[float] = []

    async def run() -> None:
        loop = asyncio.get_running_loop()

        async def on_frame(_bgr: np.ndarray) -> None:
            seen.append(loop.time())

        camera = LiveKitCamera(
            url="ws://livekit.test", api_key="key", api_secret="secret", room="r", source="camera-a",
            on_frame=on_frame, max_fps=20,
        )
        task = asyncio.create_task(camera.run())
        for _ in range(100):  # far more than 20 FPS
            livekit.camera.show(RED, size=(16, 16))
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    allowed = 20 * (seen[-1] - seen[0])  # measured, because timers of some systems are coarse
    assert 0.5 * allowed <= len(seen) <= allowed + 3


def test_broken_frames_are_reported_once(
    livekit: _FakeLiveKit, manager: SessionManager, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> None:
        session = manager.get_or_create("annie-a")
        works = session.process_frame
        attempts = []

        async def broken(frame: Any) -> None:
            attempts.append(frame)
            raise RuntimeError("GPU engine failed")

        monkeypatch.setattr(session, "process_frame", broken)
        cameras = LiveCameras(manager)
        cameras.start()
        try:
            for _ in range(5):
                livekit.camera.show(RED)
                await asyncio.sleep(0.02)
            await _until(lambda: len(attempts) >= 3)
            assert cameras.status()["annie-a"]["state"] == "failing"
            assert sum("GPU engine failed" in (r.exc_text or "") for r in caplog.records) == 1
            monkeypatch.setattr(session, "process_frame", works)
            livekit.camera.show(RED)
            await _until(lambda: cameras.status()["annie-a"]["state"] == "streaming")
        finally:
            await cameras.aclose()

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())


def test_missing_livekit_settings_stop_the_service_with_a_clear_message(
    livekit: _FakeLiveKit, manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LIVEKIT_API_SECRET")
    with pytest.raises(RuntimeError, match=r"annie-a.*LIVEKIT_API_SECRET is not set"):
        LiveCameras(manager).start()


@contextlib.asynccontextmanager
async def _robot_and_brain(manager: SessionManager):
    robot, brain = _InMemoryWebSocket(), _InMemoryWebSocket(query_params={"gaze_summary_hz": "30"})
    channels = [
        asyncio.create_task(handle_robot_websocket(robot, "annie-a", manager)),  # type: ignore[arg-type]
        asyncio.create_task(handle_brain_websocket(brain, "annie-a", manager)),  # type: ignore[arg-type]
    ]
    cameras = LiveCameras(manager)
    cameras.start()
    try:
        await _until(lambda: robot.accepted and brain.accepted)
        yield robot, brain, cameras
    finally:
        await cameras.aclose()
        await robot.client_disconnect()
        await brain.client_disconnect()
        await asyncio.gather(*channels)


async def _receive(ws: _InMemoryWebSocket, kind: str, **expected: Any) -> dict[str, Any]:
    while True:
        message = await ws.client_recv_json()
        if message["type"] == kind and all(message.get(k) == v for k, v in expected.items()):
            return message


async def _received_until(ws: _InMemoryWebSocket, kind: str, **expected: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    while not messages or messages[-1]["type"] != kind or any(messages[-1].get(k) != v for k, v in expected.items()):
        messages.append(await ws.client_recv_json())
    return messages


def _received_so_far(ws: _InMemoryWebSocket) -> list[dict[str, Any]]:
    return [ws._out_q.get_nowait() for _ in range(ws._out_q.qsize())]


def test_robot_gets_positions_and_brain_gets_answers_for_frames_v3_fetched(
    livekit: _FakeLiveKit, manager: SessionManager
) -> None:
    async def run() -> None:
        async with _robot_and_brain(manager) as (robot, brain, _cameras):
            livekit.camera.show(RED, size=(640, 480))

            positions = (await _receive(robot, "gaze_target"))["gaze_target"]
            assert positions["target_person_id"] == positions["people"][0]["person_id"]
            assert positions["body_box"] == positions["people"][0]["body_box"] is not None
            assert positions["face_box"] == positions["people"][0]["face_box"] is not None

            summary = await _receive(brain, "gaze_summary")
            assert summary["people_count"] == 1 and summary["people"][0]["label"] == "中间的人"
            assert summary["gaze_target"]["target_person_id"] == positions["target_person_id"]

            # Two sentences right after each other: the first is told that nothing will come
            for turn, text in (("turn-1", "你看这个好看吗"), ("turn-2", "那这个呢")):
                await brain.client_send_json({"type": "asr", "payload": {"utterance_id": turn, "text": text}})
            replaced = await _receive(brain, "asr_ack")
            assert (replaced["utterance_id"], replaced["triggered"]) == ("turn-1", False)
            answer = await _receive(brain, "vision_feedback", source="asr")
            assert (answer["feedback"]["utterance_id"], answer["feedback"]["status"]) == ("turn-2", "ok")
            assert answer["feedback"]["semantic_answer"] == "杯子是蓝色的"
            assert (answer["feedback"]["emotion"], answer["feedback"]["emotion_intensity"]) == ("happy", "strong")

            asked = {"request_id": "look-1", "action": "ask_vision", "question": "左边有什么", "fresh_frame": True}
            await brain.client_send_json({"type": "directive", "payload": asked})
            await asyncio.sleep(0.25)
            livekit.camera.show(RED, size=(640, 480))
            result = (await _receive(brain, "directive_result"))["result"]
            assert result["ok"] is True and result["request_id"] == "look-1"
            assert result["feedback"]["semantic_answer"] == "杯子是蓝色的"

    asyncio.run(run())


def test_robot_and_brain_get_the_positions_of_every_frame_unless_switched_off(
    livekit: _FakeLiveKit, manager: SessionManager
) -> None:
    def coordinates_in(value: Any) -> set[str]:
        if isinstance(value, list):
            return set().union(*map(coordinates_in, value))
        if not isinstance(value, dict):
            return set()
        found = {"face_box", "body_box", "bbox", "face_bbox", "frame_width", "frame_height", "frame_size"} & set(value)
        return found.union(*map(coordinates_in, value.values()))

    async def run() -> None:
        async with _robot_and_brain(manager) as (robot, brain, cameras):

            async def show(frames: int) -> None:
                for _ in range(frames):
                    handled = cameras.status()["annie-a"]["frames"]
                    await asyncio.sleep(0.02)
                    livekit.camera.show(RED, size=(640, 480))
                    await _until(lambda: cameras.status()["annie-a"]["frames"] == handled + 1)

            async def use_the_brain_channel() -> list[dict[str, Any]]:
                look_at = {"request_id": "look", "action": "look_at", "target_person_id": "person_1"}
                await brain.client_send_json({"type": "directive", "payload": look_at})
                await brain.client_send_json({"type": "get_state"})
                turn = f"turn-{manager.calibration_store.version}"
                await brain.client_send_json({"type": "asr", "payload": {"utterance_id": turn, "text": "你看这个"}})
                await show(3)
                return await _received_until(brain, "vision_feedback", source="asr")

            def positions(messages: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
                return {m["frame_id"]: m for m in messages if m["type"] == "gaze_target" and "source" not in m}

            await show(2)
            to_brain = await use_the_brain_channel() + _received_so_far(brain)
            to_robot = _received_so_far(robot)
            for_brain, for_robot = positions(to_brain), positions(to_robot)
            assert len(for_brain) >= 3 and for_brain == {i: for_robot[i] for i in for_brain}
            newest = for_brain[max(for_brain)]
            target = newest["gaze_target"]
            assert target["face_box"] and (target["frame_width"], target["frame_height"]) == (640, 480)
            assert target["people"][0]["person_id"] == target["target_person_id"]
            assert newest["compat_v2"]["vision_people"]["people"][0]["face_bbox"] == target["face_box"]
            for messages in (to_brain, to_robot):  # a change of whom to follow does not wait for a frame
                assert any(m["type"] == "gaze_target" and m.get("source") == "directive" for m in messages)
            assert all(m["type"] == "gaze_target" for m in to_brain if coordinates_in(m))

            manager.calibration_store.patch({"attention": {"send_gaze_target": False}})  # without a restart
            to_brain = await use_the_brain_channel()
            await show(3)
            to_brain += _received_so_far(brain)
            assert {m["type"] for m in to_brain} == {"gaze_summary", "vision_feedback", "session_state", "directive_result"}
            assert not any(coordinates_in(m) for m in to_brain + _received_so_far(robot))
            assert any(m["type"] == "gaze_summary" and m["gaze_target"]["target_person_id"] for m in to_brain)

    asyncio.run(run())


def test_brain_can_have_a_face_remembered_and_forgotten(livekit: _FakeLiveKit, manager: SessionManager) -> None:
    async def run() -> None:
        async with _robot_and_brain(manager) as (_robot, brain, _cameras):

            async def directive(action: str, **fields: Any) -> dict[str, Any]:
                payload = {"request_id": action, "action": action, **fields}
                await brain.client_send_json({"type": "directive", "payload": payload})
                while True:
                    livekit.camera.show(RED, size=(640, 480))
                    await asyncio.sleep(0.03)
                    for message in _received_so_far(brain):
                        if message["type"] == "directive_result":
                            return message["result"]

            livekit.camera.show(RED, size=(640, 480))
            await _receive(brain, "gaze_summary")
            remembered = await directive("remember_face", target_name="小明")
            assert (remembered["ok"], remembered["name"]) == (True, "小明")
            livekit.camera.show(RED, size=(640, 480))
            assert (await _receive(brain, "gaze_summary"))["people"][0]["name"] == "小明"
            assert [person["name"] for person in (await directive("list_faces"))["people"]] == ["小明"]
            assert (await directive("forget_face", target_name="小明"))["ok"] is True

    asyncio.run(run())


def test_robot_that_pushes_its_frames_gets_descriptions_but_no_positions_while_off(manager: SessionManager) -> None:
    manager.calibration_store.patch({"attention": {"send_gaze_target": False}})

    async def run() -> None:
        rid = "pushes-its-own-frames"
        session = manager.get_or_create(rid)
        image = np.full((480, 640, 3), 120, np.uint8)
        await session.process_frame(StereoFrame(rid, 1, 1000, 1000, image))
        await _until(lambda: session._pending_async_feedback is not None)  # finished while the robot was offline

        robot = _InMemoryWebSocket()
        channel = asyncio.create_task(handle_robot_websocket(robot, rid, manager))  # type: ignore[arg-type]
        meta = StereoFrameMeta(robot_id=rid, frame_id=2, device_ts_ms=1100, width=640, height=480)
        await robot.client_send_bytes(pack_bgr_frame_to_ws_binary(meta, image))
        assert (await robot.client_recv_json())["type"] == "vision_feedback"
        await asyncio.sleep(0.05)
        assert session.frame_ring.latest().frame.frame_id == 2
        assert _received_so_far(robot) == []
        await robot.client_disconnect()
        await channel

    asyncio.run(run())
