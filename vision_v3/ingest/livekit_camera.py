"""Fetch a robot's picture from its LiveKit room, the way the brain does.

V3 joins as a hidden participant that may only watch, and subscribes to one video track: the
camera's. LiveKit delivers pictures only, no neck pose and no sound direction, and no capture time
either, so frames are stamped when they arrive.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import importlib.util
import logging
import os
import secrets
import time
from typing import Any, Awaitable, Callable

import numpy as np

from vision_v3.config import RobotRegistryConfig
from vision_v3.core.types import StereoFrame
from vision_v3.session.manager import SessionManager

logger = logging.getLogger(__name__)

URL_ENV = "LIVEKIT_URL"
API_KEY_ENV = "LIVEKIT_API_KEY"
API_SECRET_ENV = "LIVEKIT_API_SECRET"
RETRY_S = 5.0
SILENCE_S = 10.0  # so long without a picture although the camera is on means that something is stuck
CONNECT_TIMEOUT_S = 10.0
DISCONNECT_TIMEOUT_S = 3.0


def _to_bgr(frame: Any, rgb24: Any) -> np.ndarray:
    rgb = frame.convert(rgb24)
    pixels = np.frombuffer(rgb.data, dtype=np.uint8).reshape(rgb.height, rgb.width, 3)
    return np.ascontiguousarray(pixels[:, :, ::-1])


def _from_environment(*names: str) -> list[str]:
    values = [os.environ.get(name, "").strip() for name in names]
    missing = [name for name, value in zip(names, values, strict=True) if not value]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} is not set")
    return values


def camera_token(robot_id: str, registry: RobotRegistryConfig, *, days: int = 365) -> str:
    """What a robot's board needs to publish its camera. It opens no other robot's room, and does not
    allow watching. A board that is already connected stays connected when it expires."""
    from livekit import api

    config = registry.profile_for(robot_id).live_camera
    if config is None:
        raise RuntimeError(f"robot {robot_id!r} has no live_camera in the robot registry")
    key, secret = _from_environment(API_KEY_ENV, API_SECRET_ENV)
    grants = api.VideoGrants(
        room_join=True, room=config.room, can_publish=True, can_publish_data=False, can_subscribe=False
    )
    token = api.AccessToken(key, secret).with_identity(config.source).with_grants(grants)
    return token.with_ttl(datetime.timedelta(days=days)).to_jwt()


class LiveKitCamera:
    """One camera: connect, stay connected, and hand over the newest frame whenever the last is done."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        api_secret: str,
        room: str,
        source: str,
        on_frame: Callable[[np.ndarray], Awaitable[None]],
        max_fps: float = 15.0,
        label: str = "",
    ) -> None:
        self._url, self._api_key, self._api_secret = url, api_key, api_secret
        self._room_name, self._source = room, source
        self._on_frame = on_frame
        self._min_gap_s = 1.0 / max_fps
        self._label = label or room
        self.state = "connecting"  # connecting -> waiting_for_camera -> streaming (or failing)
        self._reason = ""
        self.frames = 0
        self.last_frame_mono: float | None = None
        self._alive_mono = 0.0  # when a picture came last, or none was to be expected

    async def run(self) -> None:
        """Run until cancelled. A lost connection only means no picture until the next attempt."""
        while True:
            try:
                await self._watch_room()
                reason = "disconnected"
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
            self._set_state("connecting", reason)
            await asyncio.sleep(RETRY_S)

    async def _watch_room(self) -> None:
        from livekit import rtc

        room = rtc.Room()
        disconnected = asyncio.Event()
        readers: list[asyncio.Task[None]] = []

        def camera_videos() -> list[Any]:
            camera = room.remote_participants.get(self._source)
            published = camera.track_publications.values() if camera is not None else ()
            return [video for video in published if video.kind == rtc.TrackKind.KIND_VIDEO]

        def subscribe(*_args: Any) -> None:
            for video in camera_videos():
                if video.track is None:  # doing it twice would interrupt the picture
                    video.set_subscribed(True)

        def stop_reading(*_args: Any) -> None:
            while readers:
                readers.pop().cancel()

        def on_subscribed(track: Any, _publication: Any, participant: Any) -> None:
            if participant.identity == self._source and track.kind == rtc.TrackKind.KIND_VIDEO:
                stop_reading()
                readers.append(asyncio.create_task(self._read(rtc, track)))

        def on_unsubscribed(track: Any, _publication: Any, participant: Any) -> None:
            if participant.identity == self._source and track.kind == rtc.TrackKind.KIND_VIDEO:
                stop_reading()
                self._set_state("waiting_for_camera", "camera stopped publishing")

        room.on("track_published", subscribe)
        # It has no effect while V3 itself is still reconnecting, and the camera may be back first
        room.on("reconnected", subscribe)
        room.on("track_subscribed", on_subscribed)
        room.on("track_unsubscribed", on_unsubscribed)
        room.on("disconnected", lambda *_args: disconnected.set())
        try:
            await asyncio.wait_for(
                room.connect(self._url, self._token(), rtc.RoomOptions(auto_subscribe=False)),
                CONNECT_TIMEOUT_S,
            )
            self._set_state("waiting_for_camera", "joined the room")
            subscribe()
            self._alive_mono = time.monotonic()
            while not disconnected.is_set():
                if all(video.muted for video in camera_videos()):
                    self._alive_mono = time.monotonic()
                elif time.monotonic() - self._alive_mono > SILENCE_S:
                    raise TimeoutError(f"the camera is on, but no picture came for {SILENCE_S:g} s")
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(disconnected.wait(), SILENCE_S / 10)
        finally:
            stop_reading()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(room.disconnect(), DISCONNECT_TIMEOUT_S)

    def _token(self) -> str:
        from livekit import api

        grants = api.VideoGrants(
            room_join=True,
            room=self._room_name,
            can_publish=False,
            can_publish_data=False,
            can_subscribe=True,
            hidden=True,
        )
        return (
            api.AccessToken(self._api_key, self._api_secret)
            .with_identity(f"vision-v3-{self._label}-{secrets.token_hex(4)}")
            .with_ttl(datetime.timedelta(hours=6))  # only needed to join; the server renews live sessions
            .with_grants(grants)
            .to_jwt()
        )

    async def _read(self, rtc: Any, track: Any) -> None:
        stream = rtc.VideoStream(track, capacity=1)  # frames arriving while one is processed are dropped
        due = 0.0
        try:
            async for event in stream:
                self._alive_mono = now = time.monotonic()
                if now < due:
                    continue
                due = max(due + self._min_gap_s, now)
                try:
                    bgr = await asyncio.to_thread(_to_bgr, event.frame, rtc.VideoBufferType.RGB24)
                    await self._on_frame(bgr)
                except Exception:
                    if self.state != "failing":  # say it once, not on every frame
                        logger.exception("live camera %s: frames cannot be processed", self._label)
                    self._set_state("failing", "see the error above")
                    continue
                self.frames += 1
                self.last_frame_mono = time.monotonic()
                self._set_state("streaming", "receiving frames")
        finally:
            await stream.aclose()

    def _set_state(self, state: str, reason: str) -> None:
        if (state, reason) != (self.state, self._reason):  # a retry that fails the same way is no news
            logger.warning("live camera %s: %s (%s)", self._label, state, reason)
            self.state, self._reason = state, reason


class LiveCameras:
    """Feeds every robot that has ``live_camera`` configured; all others still push their frames."""

    def __init__(self, manager: SessionManager) -> None:
        self._manager = manager
        self._cameras: dict[str, LiveKitCamera] = {}
        self._tasks: list[asyncio.Task[None]] = []

    def start(self) -> None:
        robots = {
            robot_id: profile.live_camera
            for robot_id, profile in self._manager.robot_registry.robots.items()
            if profile.live_camera is not None
        }
        if not robots:
            return
        try:
            url, api_key, api_secret = _from_environment(URL_ENV, API_KEY_ENV, API_SECRET_ENV)
        except RuntimeError as exc:
            raise RuntimeError(f"robots {sorted(robots)} use live_camera, but {exc}") from None
        if importlib.util.find_spec("livekit") is None:
            raise RuntimeError(f'robots {sorted(robots)} use live_camera, which needs: pip install -e ".[live]"')
        for robot_id, config in robots.items():
            camera = LiveKitCamera(
                url=url,
                api_key=api_key,
                api_secret=api_secret,
                room=config.room,
                source=config.source,
                max_fps=config.max_fps,
                on_frame=self._feed(robot_id),
                label=robot_id,
            )
            self._cameras[robot_id] = camera
            self._tasks.append(asyncio.create_task(camera.run(), name=f"live-camera:{robot_id}"))

    def _feed(self, robot_id: str) -> Callable[[np.ndarray], Awaitable[None]]:
        frame_id = 0

        async def on_frame(bgr: np.ndarray) -> None:
            nonlocal frame_id
            frame_id += 1
            now_ms = int(time.time() * 1000)
            session = self._manager.get_or_create(robot_id)
            await session.process_frame(
                StereoFrame(
                    robot_id=robot_id,
                    frame_id=frame_id,
                    device_ts_ms=now_ms,
                    received_ts_ms=now_ms,
                    left_bgr=bgr,
                )
            )

        return on_frame

    def status(self) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        return {
            robot_id: {
                "state": camera.state,
                "frames": camera.frames,
                "last_frame_age_ms": None
                if camera.last_frame_mono is None
                else round((now - camera.last_frame_mono) * 1000),
            }
            for robot_id, camera in self._cameras.items()
        }

    async def aclose(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
