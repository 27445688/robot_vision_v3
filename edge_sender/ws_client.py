"""Production async WebSocket client & CLI streamer for ``WS /ws/v3/robot/{robot_id}``.

Streams hardware-synchronized Side-by-Side (SxS) stereo JPEG binary frames + DOA/neck telemetry
to the Robot Vision V3 cloud gateway while concurrently receiving 15-30 Hz ``gaze_target``
commands and real-time asynchronous ``vision_feedback`` pushes from Qwen4.

Production features matching ``brain_sdk.BrainVisionWsClient``:
  - Optional Bearer token auth & automatic loopback proxy bypass
  - Exponential-backoff auto-reconnect on transient network drops
  - Optional heartbeat ping keepalive that triggers reconnect on stalled sockets
  - Graceful frame drop when temporarily disconnected so 30 Hz camera loops never stall
  - Bounded in-flight timestamp tracking & bounded stats deques (zero long-run memory growth)
"""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from edge_sender.stereo_sxs import PackedStereoPacket, build_stereo_packet
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry, StereoFrameMeta, VisionDirective
from vision_v3.gateway.ws_protocol import pack_ws_binary_frame

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None  # type: ignore[assignment]

WsConnector = Callable[[str, dict[str, Any]], Awaitable[Any]]


def encode_bgr_to_jpeg(bgr: np.ndarray, *, quality: int = 80) -> bytes:
    """Encode BGR uint8 image to JPEG bytes (fast OpenCV SIMD path with PIL fallback)."""
    q = max(30, min(95, int(quality)))
    if _cv2 is not None:
        ok, buf = _cv2.imencode(".jpg", bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            return buf.tobytes()
    buf_io = io.BytesIO()
    rgb = bgr[:, :, :3][:, :, ::-1] if (bgr.ndim == 3 and bgr.shape[2] >= 3) else bgr
    Image.fromarray(np.ascontiguousarray(rgb)).convert("RGB").save(buf_io, format="JPEG", quality=q)
    return buf_io.getvalue()


def pack_stereo_packet_to_ws_binary(packet: PackedStereoPacket, *, jpeg_quality: int = 80) -> bytes:
    """Serialize a ``PackedStereoPacket`` into the V3 zero-Base64 binary WebSocket frame."""
    jpeg_bytes = encode_bgr_to_jpeg(packet.sxs_bgr, quality=jpeg_quality)
    return pack_ws_binary_frame(packet.meta, jpeg_bytes, telemetry=packet.telemetry)


def pack_bgr_frame_to_ws_binary(
    meta: StereoFrameMeta,
    frame_bgr: np.ndarray,
    *,
    telemetry: EmbeddedTelemetry | None = None,
    jpeg_quality: int = 80,
) -> bytes:
    """Serialize any raw BGR frame (already SxS or mono) into a binary WebSocket frame."""
    jpeg_bytes = encode_bgr_to_jpeg(frame_bgr, quality=jpeg_quality)
    return pack_ws_binary_frame(meta, jpeg_bytes, telemetry=telemetry)


def _is_loopback_ws(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


async def _default_ws_connect(url: str, kwargs: dict[str, Any]) -> Any:
    import websockets

    return await websockets.connect(url, **kwargs)


MAX_TRACKED_FRAME_TIMESTAMPS = 256


@dataclass
class EdgeStreamStats:
    robot_id: str
    connect_count: int = 0
    reconnect_count: int = 0
    frames_sent: int = 0
    frames_dropped_disconnected: int = 0
    gaze_received: int = 0
    feedback_received: int = 0
    legacy_face_hits: int = 0
    errors: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=200))
    rtt_ms_samples: deque[float] = field(default_factory=lambda: deque(maxlen=2000))
    ping_rtt_ms: float | None = None
    last_gaze: dict[str, Any] | None = None
    last_feedback: dict[str, Any] | None = None
    dropped_frames_server: int = 0


class EdgeVisionWsClient:
    """Async bidirectional WebSocket client for one desktop robot with auto-reconnect & heartbeat."""

    def __init__(
        self,
        base_ws_url: str,
        robot_id: str,
        *,
        jpeg_quality: int = 80,
        auth_token: str | None = None,
        auto_reconnect: bool = True,
        reconnect_min_s: float = 0.5,
        reconnect_max_s: float = 10.0,
        heartbeat_interval_s: float = 0.0,
        on_gaze: Callable[[dict[str, Any]], Any] | None = None,
        on_feedback: Callable[[dict[str, Any]], Any] | None = None,
        on_error: Callable[[dict[str, Any]], Any] | None = None,
        connector: WsConnector | None = None,
    ) -> None:
        self.base_ws_url = base_ws_url.rstrip("/")
        self.robot_id = robot_id.strip()
        if not self.robot_id:
            raise ValueError("robot_id must be non-empty")
        self.jpeg_quality = jpeg_quality
        self.auth_token = auth_token
        self.auto_reconnect = auto_reconnect
        self.reconnect_min_s = max(0.02, float(reconnect_min_s))
        self.reconnect_max_s = max(self.reconnect_min_s, float(reconnect_max_s))
        self.heartbeat_interval_s = max(0.0, float(heartbeat_interval_s))
        self._on_gaze = on_gaze
        self._on_feedback = on_feedback
        self._on_error = on_error
        self._connector: WsConnector = connector or _default_ws_connect

        self._ws: Any = None
        self._loop_task: asyncio.Task[None] | None = None
        self._hb_task: asyncio.Task[None] | None = None
        self._send_lock: asyncio.Lock | None = None
        self._connected_event: asyncio.Event | None = None
        self._ping_event: asyncio.Event | None = None
        self._send_ts_by_frame: OrderedDict[int, float] = OrderedDict()
        self._ping_t0: float = 0.0
        self._closing = False
        self.stats = EdgeStreamStats(robot_id=self.robot_id)

    @property
    def endpoint_url(self) -> str:
        if "/ws/v3/robot/" in self.base_ws_url:
            return self.base_ws_url
        return f"{self.base_ws_url}/ws/v3/robot/{self.robot_id}"

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._closing

    async def __aenter__(self) -> "EdgeVisionWsClient":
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
        """Open initial WebSocket connection and start background receive/reconnect/heartbeat loops."""
        self._closing = False
        self._send_lock = asyncio.Lock()
        self._connected_event = asyncio.Event()
        self._ping_event = asyncio.Event()
        await self._open_socket()
        self._loop_task = asyncio.create_task(self._session_loop())
        if self.heartbeat_interval_s > 0.0:
            self._hb_task = asyncio.create_task(self._heartbeat_loop())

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

    async def _send_locked(self, data: str | bytes) -> None:
        ws = self._ws
        if ws is None:
            raise ConnectionError("EdgeVisionWsClient is not connected")
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
        async with self._send_lock:
            await ws.send(data)

    def _record_sent_frame_ts(self, frame_id: int, ts_mono: float) -> None:
        self._send_ts_by_frame[frame_id] = ts_mono
        self._send_ts_by_frame.move_to_end(frame_id)
        while len(self._send_ts_by_frame) > MAX_TRACKED_FRAME_TIMESTAMPS:
            self._send_ts_by_frame.popitem(last=False)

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

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "pong":
            self.stats.ping_rtt_ms = round((time.perf_counter() - self._ping_t0) * 1000.0, 2)
            if self._ping_event is not None:
                self._ping_event.set()
        elif mtype == "gaze_target":
            self.stats.gaze_received += 1
            self.stats.last_gaze = msg.get("gaze_target")
            if "dropped_frames" in msg:
                self.stats.dropped_frames_server = int(msg.get("dropped_frames", 0))
            fid = msg.get("frame_id")
            if isinstance(fid, int) and fid in self._send_ts_by_frame:
                rtt = (time.perf_counter() - self._send_ts_by_frame.pop(fid)) * 1000.0
                self.stats.rtt_ms_samples.append(round(rtt, 2))
            tracks = msg.get("compat_v2", {}).get("legacy_face", {}).get("tracks", [])
            if tracks:
                self.stats.legacy_face_hits += 1
            await self._dispatch_cb(self._on_gaze, msg)
            if msg.get("feedback") is not None:
                self.stats.feedback_received += 1
                self.stats.last_feedback = msg["feedback"]
                await self._dispatch_cb(self._on_feedback, msg)
        elif mtype == "vision_feedback":
            self.stats.feedback_received += 1
            self.stats.last_feedback = msg.get("feedback")
            await self._dispatch_cb(self._on_feedback, msg)
        elif mtype == "error":
            self.stats.errors.append(msg)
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
                self._send_ts_by_frame.clear()
            if not self.auto_reconnect or self._closing:
                return
            await asyncio.sleep(backoff)
            backoff = min(self.reconnect_max_s, backoff * 2.0)

    async def _heartbeat_loop(self) -> None:
        while not self._closing:
            await asyncio.sleep(self.heartbeat_interval_s)
            if self._closing or self._ws is None:
                continue
            rtt = await self.ping(timeout_s=min(5.0, max(0.05, self.heartbeat_interval_s * 0.6)))
            if rtt is None and self._ws is not None and not self._closing:
                try:
                    await self._ws.close()
                except Exception:
                    pass

    async def ping(self, timeout_s: float = 3.0) -> float | None:
        if self._ws is None:
            return None
        if self._ping_event is None:
            self._ping_event = asyncio.Event()
        self._ping_event.clear()
        self._ping_t0 = time.perf_counter()
        try:
            await self._send_locked(json.dumps({"type": "ping", "ts_ms": int(time.time() * 1000)}))
            await asyncio.wait_for(self._ping_event.wait(), timeout=timeout_s)
        except Exception:
            return None
        return self.stats.ping_rtt_ms

    async def send_telemetry(self, tel: EmbeddedTelemetry, *, ack: bool = False) -> bool:
        if self._ws is None:
            return False
        try:
            await self._send_locked(json.dumps({"type": "telemetry", "payload": tel.model_dump(), "ack": ack}))
            return True
        except Exception:
            return False

    async def send_binary_frame(
        self,
        meta: StereoFrameMeta,
        frame_bgr: np.ndarray,
        *,
        telemetry: EmbeddedTelemetry | None = None,
        drop_if_disconnected: bool = True,
    ) -> bool:
        """Encode & send a raw SxS or mono BGR frame as a zero-Base64 binary WebSocket message."""
        if self._ws is None:
            if drop_if_disconnected:
                self.stats.frames_dropped_disconnected += 1
                return False
            raise ConnectionError("EdgeVisionWsClient is not connected")
        payload = pack_bgr_frame_to_ws_binary(
            meta, frame_bgr, telemetry=telemetry, jpeg_quality=self.jpeg_quality
        )
        try:
            self._record_sent_frame_ts(meta.frame_id, time.perf_counter())
            await self._send_locked(payload)
            self.stats.frames_sent += 1
            return True
        except Exception:
            self._send_ts_by_frame.pop(meta.frame_id, None)
            if drop_if_disconnected:
                self.stats.frames_dropped_disconnected += 1
                return False
            raise

    async def send_stereo_packet(
        self, packet: PackedStereoPacket, *, drop_if_disconnected: bool = True
    ) -> bool:
        return await self.send_binary_frame(
            packet.meta,
            packet.sxs_bgr,
            telemetry=packet.telemetry,
            drop_if_disconnected=drop_if_disconnected,
        )

    async def send_asr(self, asr: AsrEvent) -> None:
        await self._send_locked(json.dumps({"type": "asr", "payload": asr.model_dump()}, ensure_ascii=False))

    async def send_directive(self, directive: VisionDirective) -> None:
        await self._send_locked(json.dumps({"type": "directive", "payload": directive.model_dump()}, ensure_ascii=False))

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


def _make_demo_stereo_pair(bgr: np.ndarray, shift_px: int = 20, relief_px: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    hh, ww = bgr.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    disp = float(shift_px) + float(relief_px) * (
        np.exp(-(((xx - ww * 0.34) / (ww * 0.08)) ** 2 + ((yy - hh * 0.28) / (hh * 0.14)) ** 2))
        + np.exp(-(((xx - ww * 0.68) / (ww * 0.08)) ** 2 + ((yy - hh * 0.35) / (hh * 0.14)) ** 2))
    )
    map_x = np.clip(xx + disp, 0.0, float(ww - 1)).astype(np.float32)
    if _cv2 is not None:
        right = _cv2.remap(bgr, map_x, yy, interpolation=_cv2.INTER_LINEAR, borderMode=_cv2.BORDER_REPLICATE)
    else:
        right = np.roll(bgr, -shift_px, axis=1)
    return bgr.copy(), right


async def _run_cli(args: argparse.Namespace) -> dict[str, Any]:
    with Image.open(args.image) as im:
        bgr = np.asarray(im.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    left_bgr, right_bgr = _make_demo_stereo_pair(bgr)
    interval_s = (1.0 / float(args.fps)) if args.fps > 0 else 0.0
    token = args.token or os.environ.get("VISION_V3_API_TOKEN", "").strip() or None

    async def drive_one(idx: int) -> EdgeStreamStats:
        rid = f"{args.robot_prefix}_{idx:02d}"
        async with EdgeVisionWsClient(
            args.url,
            rid,
            jpeg_quality=args.jpeg_quality,
            auth_token=token,
            heartbeat_interval_s=args.heartbeat_s,
        ) as client:
            await client.ping()
            base_ts = int(time.time() * 1000) + idx * 17
            for f in range(args.frames):
                t0 = time.perf_counter()
                ts = base_ts + f * int(max(33, round(1000.0 / max(args.fps, 1.0))))
                pkt = build_stereo_packet(
                    robot_id=rid,
                    frame_id=f + 1,
                    device_ts_ms=ts,
                    left_bgr=left_bgr,
                    right_bgr=right_bgr,
                    doa_deg=14.0,
                    doa_confidence=0.92,
                    vad_active=(f == args.asr_frame),
                )
                await client.send_stereo_packet(pkt)
                if args.asr_text and f == args.asr_frame:
                    await client.send_asr(
                        AsrEvent(
                            robot_id=rid,
                            utterance_id=f"ws_utt_{rid}_{f}",
                            text=args.asr_text,
                            is_final=True,
                            ts_ms=ts + 15,
                        )
                    )
                if interval_s > 0:
                    rem = interval_s - (time.perf_counter() - t0)
                    if rem > 0:
                        await asyncio.sleep(rem)
            # Drain trailing gaze & async Qwen4 feedback
            deadline = time.perf_counter() + float(args.drain_s)
            want_fb = 1 if args.asr_text else 0
            while time.perf_counter() < deadline:
                if client.stats.gaze_received >= args.frames and client.stats.feedback_received >= want_fb:
                    break
                await asyncio.sleep(0.05)
            return client.stats

    t_wall0 = time.perf_counter()
    all_stats = await asyncio.gather(*(drive_one(i) for i in range(args.robots)))
    wall_s = time.perf_counter() - t_wall0
    rtts = sorted(x for st in all_stats for x in st.rtt_ms_samples)

    def pct(p: float) -> float | None:
        if not rtts:
            return None
        return round(rtts[min(len(rtts) - 1, int(round((p / 100.0) * (len(rtts) - 1))))], 2)

    summary = {
        "url": args.url,
        "robots": args.robots,
        "frames_sent_total": sum(st.frames_sent for st in all_stats),
        "gaze_received_total": sum(st.gaze_received for st in all_stats),
        "feedback_received_total": sum(st.feedback_received for st in all_stats),
        "legacy_face_hits_total": sum(st.legacy_face_hits for st in all_stats),
        "dropped_frames_server_total": sum(st.dropped_frames_server for st in all_stats),
        "dropped_frames_disconnected_total": sum(st.frames_dropped_disconnected for st in all_stats),
        "errors_total": sum(len(st.errors) for st in all_stats),
        "wall_s": round(wall_s, 3),
        "gaze_rtt_ms": {"p50": pct(50), "p95": pct(95)},
        "sample_gaze": all_stats[0].last_gaze if all_stats else None,
        "sample_feedback": next((st.last_feedback for st in all_stats if st.last_feedback), None),
    }
    if summary["frames_sent_total"] and not summary["gaze_received_total"]:
        summary["note"] = "no positions received: is attention.send_gaze_target switched on in the calibration?"
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Robot Vision V3 Edge WebSocket SxS Stereo Streamer")
    p.add_argument("--url", default="ws://127.0.0.1:8780")
    p.add_argument("--image", type=Path, default=Path("benchmarks/assets/desktop_two_people.jpg"))
    p.add_argument("--robot-prefix", default="edge_robot")
    p.add_argument("--robots", type=int, default=1)
    p.add_argument("--frames", type=int, default=15)
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--asr-text", default="你看看我手里这个杯子是什么颜色的？")
    p.add_argument("--asr-frame", type=int, default=8)
    p.add_argument("--drain-s", type=float, default=6.0)
    p.add_argument("--heartbeat-s", type=float, default=0.0, help="Optional WS heartbeat interval in seconds")
    p.add_argument("--token", default="", help="Optional Bearer auth token (or env VISION_V3_API_TOKEN)")
    ns = p.parse_args(argv)
    asyncio.run(_run_cli(ns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
