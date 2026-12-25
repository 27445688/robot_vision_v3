"""Production async Brain SDK & CLI for ``WS /ws/v3/brain/{robot_id}``.

Connects an LLM / Dialog Brain backend directly to Robot Vision V3 without routing through
the embedded robot process:
  - Receives real-time ``vision_feedback`` (scene changes, wave greetings, expression shifts, ASR),
    ``gaze_target`` with everybody's position in every frame, and rate-capped ``gaze_summary``
    updates via async/sync callbacks.
  - Sends typed ``send_asr()``, ``look_at()``, ``ask_vision()``, ``release_gaze()``,
    ``remember_face()``, ``forget_face()``, ``list_faces()`` and ``request_state()`` commands (with
    optional awaitable request/response futures).
  - Handles optional Bearer token auth, loopback proxy bypass, heartbeat ping, and exponential
    backoff auto-reconnect on network drops.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Awaitable, Callable, Literal
from urllib.parse import urlparse
import uuid

from vision_v3.contracts.messages import AsrEvent, VisionDirective

WsConnector = Callable[[str, dict[str, Any]], Awaitable[Any]]


def _is_loopback_ws(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


async def _default_ws_connect(url: str, kwargs: dict[str, Any]) -> Any:
    import websockets

    return await websockets.connect(url, **kwargs)


@dataclass
class BrainStreamStats:
    robot_id: str
    connect_count: int = 0
    reconnect_count: int = 0
    feedback_received: int = 0
    gaze_summary_received: int = 0
    positions_received: int = 0
    directive_results_received: int = 0
    asr_acks_received: int = 0
    errors: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=200))
    ping_rtt_ms: float | None = None
    last_feedback: dict[str, Any] | None = None
    last_gaze_summary: dict[str, Any] | None = None
    last_positions: dict[str, Any] | None = None
    last_session_state: dict[str, Any] | None = None


class BrainVisionWsClient:
    """Async Brain-side WebSocket client with auto-reconnect and strongly-typed commands."""

    def __init__(
        self,
        base_ws_url: str,
        robot_id: str,
        *,
        auth_token: str | None = None,
        gaze_summary_hz: float = 2.0,
        auto_reconnect: bool = True,
        reconnect_min_s: float = 0.5,
        reconnect_max_s: float = 10.0,
        heartbeat_interval_s: float = 0.0,
        on_feedback: Callable[[dict[str, Any]], Any] | None = None,
        on_gaze_summary: Callable[[dict[str, Any]], Any] | None = None,
        on_positions: Callable[[dict[str, Any]], Any] | None = None,
        on_session_state: Callable[[dict[str, Any]], Any] | None = None,
        on_directive_result: Callable[[dict[str, Any]], Any] | None = None,
        on_error: Callable[[dict[str, Any]], Any] | None = None,
        connector: WsConnector | None = None,
    ) -> None:
        self.base_ws_url = base_ws_url.rstrip("/")
        self.robot_id = robot_id.strip()
        if not self.robot_id:
            raise ValueError("robot_id must be non-empty")
        self.auth_token = auth_token
        self.gaze_summary_hz = max(0.0, min(30.0, float(gaze_summary_hz)))
        self.auto_reconnect = auto_reconnect
        self.reconnect_min_s = max(0.02, float(reconnect_min_s))
        self.reconnect_max_s = max(self.reconnect_min_s, float(reconnect_max_s))
        self.heartbeat_interval_s = max(0.0, float(heartbeat_interval_s))
        self._on_feedback = on_feedback
        self._on_gaze_summary = on_gaze_summary
        self._on_positions = on_positions
        self._on_session_state = on_session_state
        self._on_directive_result = on_directive_result
        self._on_error = on_error
        self._connector: WsConnector = connector or _default_ws_connect

        self._ws: Any = None
        self._loop_task: asyncio.Task[None] | None = None
        self._hb_task: asyncio.Task[None] | None = None
        self._send_lock: asyncio.Lock | None = None
        self._connected_event: asyncio.Event | None = None
        self._ping_event: asyncio.Event | None = None
        self._ping_t0: float = 0.0
        self._closing = False
        self._pending_directives: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_state_futs: list[asyncio.Future[dict[str, Any]]] = []
        self.stats = BrainStreamStats(robot_id=self.robot_id)

    @property
    def endpoint_url(self) -> str:
        base = self.base_ws_url
        if "/ws/v3/brain/" not in base:
            base = f"{base}/ws/v3/brain/{self.robot_id}"
        sep = "&" if "?" in base else "?"
        if "gaze_summary_hz=" not in base:
            base = f"{base}{sep}gaze_summary_hz={self.gaze_summary_hz:g}"
        return base

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._closing

    async def __aenter__(self) -> "BrainVisionWsClient":
        await self.connect()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    def _connect_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"max_size": 16 * 1024 * 1024}
        if _is_loopback_ws(self.endpoint_url):
            kwargs["proxy"] = None
        if self.auth_token:
            kwargs["additional_headers"] = {"Authorization": f"Bearer {self.auth_token}"}
        return kwargs

    async def _open_socket(self) -> Any:
        ws = await self._connector(self.endpoint_url, self._connect_kwargs())
        self._ws = ws
        self.stats.connect_count += 1
        if self._connected_event is not None:
            self._connected_event.set()
        return ws

    async def connect(self) -> None:
        """Open initial WebSocket connection and start background receive/reconnect loop."""
        self._closing = False
        self._send_lock = asyncio.Lock()
        self._connected_event = asyncio.Event()
        self._ping_event = asyncio.Event()
        await self._open_socket()
        self._loop_task = asyncio.create_task(self._session_loop())
        if self.heartbeat_interval_s > 0.0:
            self._hb_task = asyncio.create_task(self._heartbeat_loop())

    async def _dispatch_cb(self, cb: Callable[[dict[str, Any]], Any] | None, payload: dict[str, Any]) -> None:
        if cb is None:
            return
        try:
            res = cb(payload)
            if asyncio.iscoroutine(res):
                await res
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    def _fail_pending_waiters(self, exc: Exception) -> None:
        for req_id, fut in list(self._pending_directives.items()):
            self._pending_directives.pop(req_id, None)
            if not fut.done():
                fut.set_exception(exc)
        for fut in list(self._pending_state_futs):
            if not fut.done():
                fut.set_exception(exc)
        self._pending_state_futs.clear()

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "pong":
            self.stats.ping_rtt_ms = round((time.perf_counter() - self._ping_t0) * 1000.0, 2)
            if self._ping_event is not None:
                self._ping_event.set()
        elif mtype == "session_state":
            state = msg.get("state")
            self.stats.last_session_state = state if isinstance(state, dict) else msg
            for fut in list(self._pending_state_futs):
                if not fut.done():
                    fut.set_result(msg)
            self._pending_state_futs.clear()
            await self._dispatch_cb(self._on_session_state, msg)
        elif mtype == "gaze_summary":
            self.stats.gaze_summary_received += 1
            self.stats.last_gaze_summary = msg
            await self._dispatch_cb(self._on_gaze_summary, msg)
        elif mtype == "gaze_target":
            self.stats.positions_received += 1
            self.stats.last_positions = msg.get("gaze_target")
            await self._dispatch_cb(self._on_positions, msg)
        elif mtype == "vision_feedback":
            self.stats.feedback_received += 1
            self.stats.last_feedback = msg.get("feedback")
            await self._dispatch_cb(self._on_feedback, msg)
        elif mtype == "directive_result":
            self.stats.directive_results_received += 1
            result = msg.get("result") or {}
            req_id = result.get("request_id")
            if isinstance(req_id, str):
                fut = self._pending_directives.pop(req_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
            await self._dispatch_cb(self._on_directive_result, msg)
        elif mtype == "asr_ack":
            self.stats.asr_acks_received += 1
        elif mtype == "error":
            self.stats.errors.append(msg)
            req_id = msg.get("request_id")
            if isinstance(req_id, str):
                fut = self._pending_directives.pop(req_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
            await self._dispatch_cb(self._on_error, msg)

    async def _session_loop(self) -> None:
        backoff = self.reconnect_min_s
        while not self._closing:
            ws = self._ws
            if ws is None:
                try:
                    ws = await self._open_socket()
                    self.stats.reconnect_count += 1
                    backoff = self.reconnect_min_s
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if not self.auto_reconnect or self._closing:
                        return
                    await asyncio.sleep(backoff)
                    backoff = min(self.reconnect_max_s, backoff * 2.0)
                    continue
            try:
                async for raw in ws:
                    if not isinstance(raw, str):
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict):
                        await self._handle_message(msg)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            finally:
                if self._ws is ws:
                    self._ws = None
                    if self._connected_event is not None:
                        self._connected_event.clear()
                self._fail_pending_waiters(ConnectionError("brain websocket disconnected"))
            if not self.auto_reconnect or self._closing:
                return
            await asyncio.sleep(backoff)
            backoff = min(self.reconnect_max_s, backoff * 2.0)

    async def _heartbeat_loop(self) -> None:
        while not self._closing:
            await asyncio.sleep(self.heartbeat_interval_s)
            if self._closing or self._ws is None:
                continue
            rtt = await self.ping(timeout_s=min(5.0, max(1.0, self.heartbeat_interval_s * 0.5)))
            if rtt is None and self._ws is not None and not self._closing:
                try:
                    await self._ws.close()
                except Exception:
                    pass

    async def wait_connected(self, *, timeout_s: float = 5.0) -> bool:
        if self._ws is not None:
            return True
        if self._connected_event is None:
            return False
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=timeout_s)
            return self._ws is not None
        except asyncio.TimeoutError:
            return False

    async def _send_json(self, payload: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            raise ConnectionError("BrainVisionWsClient is not connected")
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
        text = json.dumps(payload, ensure_ascii=False)
        async with self._send_lock:
            await ws.send(text)

    async def ping(self, *, timeout_s: float = 3.0) -> float | None:
        if self._ws is None:
            return None
        if self._ping_event is None:
            self._ping_event = asyncio.Event()
        self._ping_event.clear()
        self._ping_t0 = time.perf_counter()
        try:
            await self._send_json({"type": "ping", "ts_ms": int(time.time() * 1000)})
            await asyncio.wait_for(self._ping_event.wait(), timeout=timeout_s)
        except Exception:
            return None
        return self.stats.ping_rtt_ms

    async def request_state(self, *, wait_timeout_s: float | None = None) -> dict[str, Any] | None:
        fut: asyncio.Future[dict[str, Any]] | None = None
        if wait_timeout_s is not None:
            fut = asyncio.get_running_loop().create_future()
            self._pending_state_futs.append(fut)
        try:
            await self._send_json({"type": "get_state"})
            if fut is None:
                return None
            return await asyncio.wait_for(fut, timeout=wait_timeout_s)
        finally:
            if fut is not None and fut in self._pending_state_futs:
                self._pending_state_futs.remove(fut)

    async def send_asr(
        self,
        text: str,
        *,
        utterance_id: str | None = None,
        is_final: bool = True,
        ts_ms: int | None = None,
        speech_started_ago_ms: int | None = None,
        speech_ended_ago_ms: int | None = None,
        speaker_name: str | None = None,
        speaker_confidence: float | None = None,
    ) -> str:
        """Send what the user said; the ``vision_feedback`` for it carries the same ``utterance_id``.

        ``speech_*_ago_ms``: how long ago the user started / finished talking. V3 then looks at a
        frame from while they were talking instead of a guess.
        """
        utt_id = utterance_id or f"utt_{uuid.uuid4().hex[:10]}"
        event = AsrEvent(
            robot_id=self.robot_id,
            utterance_id=utt_id,
            text=text,
            is_final=is_final,
            ts_ms=ts_ms if ts_ms is not None else int(time.time() * 1000),
            speech_started_ago_ms=speech_started_ago_ms,
            speech_ended_ago_ms=speech_ended_ago_ms,
            speaker_name=speaker_name,
            speaker_confidence=speaker_confidence,
        )
        await self._send_json({"type": "asr", "payload": event.model_dump()})
        return utt_id

    async def send_directive(
        self,
        directive: VisionDirective,
        *,
        wait_timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        fut: asyncio.Future[dict[str, Any]] | None = None
        if wait_timeout_s is not None:
            fut = asyncio.get_running_loop().create_future()
            self._pending_directives[directive.request_id] = fut
        try:
            await self._send_json({"type": "directive", "payload": directive.model_dump()})
            if fut is None:
                return None
            return await asyncio.wait_for(fut, timeout=wait_timeout_s)
        finally:
            if fut is not None:
                self._pending_directives.pop(directive.request_id, None)

    async def look_at(
        self,
        *,
        target_name: str | None = None,
        target_person_id: str | None = None,
        ttl_ms: int | None = None,
        request_id: str | None = None,
        wait_timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        directive = VisionDirective(
            robot_id=self.robot_id,
            request_id=request_id or f"dir_{uuid.uuid4().hex[:10]}",
            action="look_at",
            target_name=target_name,
            target_person_id=target_person_id,
            ttl_ms=ttl_ms,
            ts_ms=int(time.time() * 1000),
        )
        return await self.send_directive(directive, wait_timeout_s=wait_timeout_s)

    async def ask_vision(
        self,
        question: str,
        *,
        fresh_frame: bool = False,
        request_id: str | None = None,
        wait_timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        """Ask about the picture. ``fresh_frame``: only use one captured after this request, e.g.
        because the robot has just turned its head."""
        directive = VisionDirective(
            robot_id=self.robot_id,
            request_id=request_id or f"ask_{uuid.uuid4().hex[:10]}",
            action="ask_vision",
            question=question,
            fresh_frame=fresh_frame,
            ts_ms=int(time.time() * 1000),
        )
        return await self.send_directive(directive, wait_timeout_s=wait_timeout_s)

    async def release_gaze(
        self,
        *,
        request_id: str | None = None,
        wait_timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        directive = VisionDirective(
            robot_id=self.robot_id,
            request_id=request_id or f"rel_{uuid.uuid4().hex[:10]}",
            action="release_gaze",
            ts_ms=int(time.time() * 1000),
        )
        return await self.send_directive(directive, wait_timeout_s=wait_timeout_s)

    async def remember_face(
        self, name: str, *, target_person_id: str | None = None, wait_timeout_s: float | None = 15.0
    ) -> dict[str, Any] | None:
        """Have V3 learn the face of whoever the robot is talking with. It takes two seconds of looking
        into the camera, and gives up after ten."""
        return await self._face_directive("remember_face", wait_timeout_s, name, target_person_id)

    async def forget_face(self, name: str, *, wait_timeout_s: float | None = 5.0) -> dict[str, Any] | None:
        return await self._face_directive("forget_face", wait_timeout_s, name)

    async def list_faces(self, *, wait_timeout_s: float | None = 5.0) -> dict[str, Any] | None:
        return await self._face_directive("list_faces", wait_timeout_s)

    async def _face_directive(
        self,
        action: Literal["remember_face", "forget_face", "list_faces"],
        wait_timeout_s: float | None,
        name: str | None = None,
        person_id: str | None = None,
    ) -> dict[str, Any] | None:
        directive = VisionDirective(
            robot_id=self.robot_id,
            request_id=f"face_{uuid.uuid4().hex[:10]}",
            action=action,
            target_name=name,
            target_person_id=person_id,
        )
        return await self.send_directive(directive, wait_timeout_s=wait_timeout_s)

    async def close(self) -> None:
        self._closing = True
        if self._hb_task is not None:
            self._hb_task.cancel()
            await asyncio.gather(self._hb_task, return_exceptions=True)
            self._hb_task = None
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
            self._loop_task = None
        self._fail_pending_waiters(ConnectionError("BrainVisionWsClient closed"))


async def _run_cli(args: argparse.Namespace) -> dict[str, Any]:
    token = args.token or os.environ.get("VISION_V3_API_TOKEN", "").strip() or None
    events_log: list[dict[str, Any]] = []

    def _record(msg: dict[str, Any]) -> None:
        events_log.append(msg)

    async with BrainVisionWsClient(
        args.url,
        args.robot,
        auth_token=token,
        gaze_summary_hz=args.gaze_summary_hz,
        on_feedback=_record,
        on_gaze_summary=_record,
    ) as brain:
        ping_ms = await brain.ping()
        dir_resp = None
        if args.look_at:
            dir_resp = await brain.look_at(target_name=args.look_at, wait_timeout_s=5.0)
        if args.ask:
            dir_resp = await brain.ask_vision(args.ask, wait_timeout_s=10.0)
        if args.remember:
            dir_resp = await brain.remember_face(args.remember)
        if args.forget:
            dir_resp = await brain.forget_face(args.forget)
        if args.asr:
            await brain.send_asr(args.asr)
        if args.listen_s > 0:
            await asyncio.sleep(args.listen_s)
        summary = {
            "url": brain.endpoint_url,
            "robot_id": args.robot,
            "ping_rtt_ms": ping_ms,
            "feedback_received": brain.stats.feedback_received,
            "gaze_summary_received": brain.stats.gaze_summary_received,
            "positions_received": brain.stats.positions_received,
            "directive_result": dir_resp,
            "last_feedback": brain.stats.last_feedback,
            "last_gaze_summary": brain.stats.last_gaze_summary,
            "last_positions": brain.stats.last_positions,
            "errors": list(brain.stats.errors),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Robot Vision V3 Brain WebSocket SDK CLI")
    p.add_argument("--url", default="ws://127.0.0.1:8780")
    p.add_argument("--robot", default="robot_a")
    p.add_argument("--token", default="", help="Optional Bearer auth token (or env VISION_V3_API_TOKEN)")
    p.add_argument("--gaze-summary-hz", type=float, default=2.0)
    p.add_argument("--asr", default="", help="Optional ASR utterance text to send")
    p.add_argument("--ask", default="", help="Optional ask_vision directive question")
    p.add_argument("--look-at", default="", help="Optional target person name for look_at directive")
    p.add_argument("--remember", default="", help="Name for the face the robot is looking at")
    p.add_argument("--forget", default="", help="Name of somebody to forget")
    p.add_argument("--listen-s", type=float, default=3.0)
    ns = p.parse_args(argv)
    asyncio.run(_run_cli(ns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
