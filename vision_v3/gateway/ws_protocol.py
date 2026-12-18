"""Bidirectional WebSocket gateway protocol for ``WS /ws/v3/robot/{robot_id}``.

Supports high-frequency (15-30 Hz) embedded uplink and real-time cloud downlink:
  - Binary uplink frame (zero Base64 overhead):
      ``[4-byte big-endian uint32 header_len][UTF-8 JSON header][raw JPEG bytes]``
      where JSON header is ``{"meta": StereoFrameMeta, "telemetry"?: EmbeddedTelemetry}``
      (or flat ``StereoFrameMeta`` fields).
  - Text JSON uplink messages (keyed by ``"type"``):
      ``telemetry``, ``frame`` (Base64 fallback), ``asr``, ``directive``, ``ping``.
  - Real-time serialized downlink pushes:
      ``gaze_target`` (fast layer, 15-30 Hz), ``vision_feedback`` (instant async Qwen4 push
      on scene_change/wave/expression/ASR without waiting for the next frame),
      ``directive_result``, ``pong``, ``error``.
  - Latest-frame-wins 1-slot mailbox prevents frame queue buildup under network/GPU jitter.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import io
import json
import struct
import time
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from PIL import Image

from vision_v3.contracts.messages import (
    AsrEvent,
    EmbeddedTelemetry,
    StereoFrameMeta,
    VisionDirective,
    VisionFeedback,
)
from vision_v3.core.types import StereoFrame, WorldSnapshot
from vision_v3.perception.stereo import split_sxs_stereo
from vision_v3.session.manager import SessionManager

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover - optional dependency
    _cv2 = None  # type: ignore[assignment]

MAX_BINARY_HEADER_BYTES = 65536
MAX_BG_TASKS_PER_CONN = 16
MAX_DEDUP_KEYS = 256


def _feedback_dedup_key(fb: VisionFeedback) -> tuple[Any, ...]:
    """Stable business dedup key (avoids Python ``id()`` address reuse after GC)."""
    return (fb.frame_id, fb.generated_ts_ms, fb.trigger, fb.utterance_id, fb.request_id)


def decode_jpeg_bytes_to_bgr(raw: bytes) -> np.ndarray:
    """Decode JPEG bytes into BGR uint8 array (fast OpenCV C++ SIMD path with PIL fallback)."""
    if not raw:
        raise ValueError("empty JPEG payload")
    if _cv2 is not None:
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            return bgr
    with Image.open(io.BytesIO(raw)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def decode_jpeg_b64_to_bgr(data_b64: str) -> np.ndarray:
    return decode_jpeg_bytes_to_bgr(base64.b64decode(data_b64))


def pack_ws_binary_frame(
    meta: StereoFrameMeta,
    jpeg_bytes: bytes,
    *,
    telemetry: EmbeddedTelemetry | None = None,
) -> bytes:
    """Pack a zero-Base64 binary WebSocket frame: [4B header_len][JSON header][JPEG bytes]."""
    header_obj: dict[str, Any] = {"type": "frame", "meta": meta.model_dump()}
    if telemetry is not None:
        header_obj["telemetry"] = telemetry.model_dump()
    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + jpeg_bytes


def unpack_ws_binary_frame(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Unpack ``[4B big-endian header_len][UTF-8 JSON header][raw JPEG bytes]``."""
    if len(data) < 8:
        raise ValueError("binary frame too short (<8 bytes)")
    (header_len,) = struct.unpack(">I", data[:4])
    if header_len <= 0 or header_len > MAX_BINARY_HEADER_BYTES:
        raise ValueError(f"invalid binary header length: {header_len}")
    if 4 + header_len >= len(data):
        raise ValueError("binary frame truncated before JPEG payload")
    header = json.loads(data[4 : 4 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("binary frame header must be a JSON object")
    return header, data[4 + header_len :]


def _build_stereo_frame(meta: StereoFrameMeta, raw_jpeg: bytes, received_ts_ms: int) -> StereoFrame:
    bgr = decode_jpeg_bytes_to_bgr(raw_jpeg)
    if meta.layout == "sxs":
        left_bgr, right_bgr = split_sxs_stereo(bgr)
    else:
        left_bgr, right_bgr = bgr, None
    return StereoFrame(
        robot_id=meta.robot_id,
        frame_id=meta.frame_id,
        device_ts_ms=meta.device_ts_ms,
        received_ts_ms=received_ts_ms,
        left_bgr=left_bgr,
        right_bgr=right_bgr,
        neck_yaw_deg=meta.neck_yaw_deg,
        neck_pitch_deg=meta.neck_pitch_deg,
        head_moving=meta.head_moving,
    )


async def handle_robot_websocket(websocket: WebSocket, robot_id: str, mgr: SessionManager) -> None:
    """Serve a bidirectional WebSocket session for one desktop robot."""
    rid = robot_id.strip()
    if not rid:
        await websocket.close(code=1008, reason="robot_id must be non-empty")
        return

    try:
        session = mgr.get_or_create(rid)
    except RuntimeError as exc:
        await websocket.close(code=1013, reason=str(exc))
        return

    await websocket.accept()
    send_lock = asyncio.Lock()
    closed = False
    pushed_keys_order: deque[tuple[Any, ...]] = deque()
    pushed_keys_set: set[tuple[Any, ...]] = set()
    bg_tasks: set[asyncio.Task[Any]] = set()

    # Latest-frame-wins 1-slot mailbox so slow GPU spikes drop stale frames instead of queueing lag
    latest_frame_slot: dict[str, Any] = {"item": None, "dropped": 0}
    frame_ready = asyncio.Event()

    def _remember_pushed(key: tuple[Any, ...]) -> None:
        if key in pushed_keys_set:
            return
        pushed_keys_set.add(key)
        pushed_keys_order.append(key)
        while len(pushed_keys_order) > MAX_DEDUP_KEYS:
            old = pushed_keys_order.popleft()
            pushed_keys_set.discard(old)

    async def safe_send(payload: dict[str, Any]) -> bool:
        nonlocal closed
        if closed:
            return False
        async with send_lock:
            if closed:
                return False
            try:
                await websocket.send_json(payload)
                return True
            except Exception:
                closed = True
                return False

    async def push_error(code: str, detail: str, *, request_id: str | None = None) -> None:
        msg: dict[str, Any] = {"type": "error", "code": code, "detail": detail}
        if request_id:
            msg["request_id"] = request_id
        await safe_send(msg)

    async def push_feedback(snapshot: WorldSnapshot | None, fb: VisionFeedback, *, source: str) -> bool:
        fb_key = _feedback_dedup_key(fb)
        if fb_key in pushed_keys_set:
            return True
        payload: dict[str, Any] = {
            "type": "vision_feedback",
            "robot_id": rid,
            "source": source,
            "feedback": fb.model_dump(),
        }
        if snapshot is not None and session.compat_adapter is not None:
            payload["compat_v2"] = {"visualllm_v2": session.compat_adapter.visualllm_v2(snapshot, fb)}
        sent = await safe_send(payload)
        if sent:
            _remember_pushed(fb_key)
        return sent

    async def on_async_feedback(snapshot: WorldSnapshot, fb: VisionFeedback) -> bool:
        return await push_feedback(snapshot, fb, source="async_frame")

    session.set_async_feedback_handler(on_async_feedback)

    async def spawn_bg(coro: Any, *, request_id: str | None = None) -> bool:
        if len(bg_tasks) >= MAX_BG_TASKS_PER_CONN:
            coro.close()
            await push_error(
                "too_many_inflight_requests",
                f"exceeded max {MAX_BG_TASKS_PER_CONN} concurrent background requests",
                request_id=request_id,
            )
            return False
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return True

    def enqueue_frame(meta: StereoFrameMeta, raw_jpeg: bytes, received_ts_ms: int) -> None:
        if latest_frame_slot["item"] is not None:
            latest_frame_slot["dropped"] += 1
        latest_frame_slot["item"] = (meta, raw_jpeg, received_ts_ms)
        frame_ready.set()

    async def frame_worker() -> None:
        while not closed:
            await frame_ready.wait()
            while not closed:
                item = latest_frame_slot["item"]
                if item is None:
                    frame_ready.clear()
                    break
                latest_frame_slot["item"] = None
                dropped_so_far = int(latest_frame_slot["dropped"])
                meta, raw_jpeg, recv_ms = item
                try:
                    frame = await asyncio.to_thread(_build_stereo_frame, meta, raw_jpeg, recv_ms)
                except Exception as exc:
                    await push_error("invalid_frame", str(exc))
                    continue
                try:
                    step = await session.process_frame(frame)
                except Exception as exc:
                    await push_error("frame_process_error", str(exc))
                    continue

                compat = dict(step.compat_v2)
                fb_obj = step.feedback
                # Avoid re-sending a feedback that was already pushed instantaneously by on_async_feedback
                if fb_obj is not None:
                    fb_key = _feedback_dedup_key(fb_obj)
                    if fb_key in pushed_keys_set:
                        fb_obj = None
                        compat.pop("visualllm_v2", None)
                    else:
                        _remember_pushed(fb_key)

                out_msg: dict[str, Any] = {
                    "type": "gaze_target",
                    "robot_id": rid,
                    "frame_id": meta.frame_id,
                    "gaze_target": step.gaze_command.model_dump(),
                    "compat_v2": compat,
                    "clock": step.clock_record,
                    "dropped_frames": dropped_so_far,
                }
                if fb_obj is not None:
                    out_msg["feedback"] = fb_obj.model_dump()
                if not await safe_send(out_msg):
                    break

    def _validate_robot_id(payload_dict: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload_dict)
        if not out.get("robot_id"):
            out["robot_id"] = rid
        elif str(out["robot_id"]).strip() != rid:
            raise ValueError(f"robot_id mismatch: path={rid!r}, payload={out['robot_id']!r}")
        return out

    async def _run_asr(asr_event: AsrEvent) -> None:
        try:
            fb = await session.handle_asr(asr_event)
            if fb is not None:
                snap = session.frame_ring.get_by_frame_id(fb.frame_id) or session.frame_ring.latest()
                await push_feedback(snap, fb, source="asr")
            else:
                await safe_send(
                    {
                        "type": "asr_ack",
                        "robot_id": rid,
                        "utterance_id": asr_event.utterance_id,
                        "triggered": False,
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await push_error("asr_error", str(exc))

    async def _run_directive(directive: VisionDirective) -> None:
        try:
            res = await session.handle_directive(directive)
            await safe_send({"type": "directive_result", "robot_id": rid, "result": res})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await push_error("directive_error", str(exc), request_id=directive.request_id)

    worker_task = asyncio.create_task(frame_worker())
    try:
        while True:
            msg = await websocket.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                break
            recv_ms = int(time.time() * 1000)

            if msg.get("bytes") is not None:
                raw_bytes: bytes = msg["bytes"]
                try:
                    header, jpeg_bytes = unpack_ws_binary_frame(raw_bytes)
                    tel_obj: EmbeddedTelemetry | None = None
                    tel_raw = header.get("telemetry")
                    if isinstance(tel_raw, dict):
                        tel_obj = EmbeddedTelemetry.model_validate(_validate_robot_id(tel_raw))
                    meta_raw = (
                        header["meta"]
                        if isinstance(header.get("meta"), dict)
                        else {k: v for k, v in header.items() if k not in {"type", "telemetry"}}
                    )
                    meta = StereoFrameMeta.model_validate(_validate_robot_id(meta_raw))
                except Exception as exc:
                    await push_error("invalid_binary_frame", str(exc))
                    continue
                if tel_obj is not None:
                    session.update_telemetry(tel_obj)
                enqueue_frame(meta, jpeg_bytes, recv_ms)
                continue

            text = msg.get("text")
            if text is None:
                continue
            try:
                data = json.loads(text)
                if not isinstance(data, dict):
                    raise ValueError("JSON message must be an object")
            except Exception as exc:
                await push_error("invalid_json", str(exc))
                continue

            kind = str(data.get("type", "")).strip().lower()
            if kind == "ping":
                await safe_send({"type": "pong", "ts_ms": data.get("ts_ms"), "server_ts_ms": recv_ms})
            elif kind == "telemetry":
                try:
                    body = data.get("payload") if isinstance(data.get("payload"), dict) else data
                    clean = {k: v for k, v in body.items() if k not in {"type", "ack"}}
                    tel = EmbeddedTelemetry.model_validate(_validate_robot_id(clean))
                    session.update_telemetry(tel)
                    if data.get("ack"):
                        await safe_send({"type": "telemetry_ack", "robot_id": rid, "device_ts_ms": tel.device_ts_ms})
                except Exception as exc:
                    await push_error("invalid_telemetry", str(exc))
            elif kind == "frame":
                try:
                    tel_obj = None
                    tel_raw = data.get("telemetry")
                    if isinstance(tel_raw, dict):
                        tel_obj = EmbeddedTelemetry.model_validate(_validate_robot_id(tel_raw))
                    meta_raw = data.get("meta")
                    if not isinstance(meta_raw, dict):
                        raise ValueError("missing 'meta' object in frame message")
                    meta = StereoFrameMeta.model_validate(_validate_robot_id(meta_raw))
                    b64 = data.get("image_jpeg_b64")
                    if not isinstance(b64, str) or len(b64) < 8:
                        raise ValueError("missing or invalid 'image_jpeg_b64'")
                    raw_jpeg = base64.b64decode(b64)
                except Exception as exc:
                    await push_error("invalid_frame", str(exc))
                    continue
                if tel_obj is not None:
                    session.update_telemetry(tel_obj)
                enqueue_frame(meta, raw_jpeg, recv_ms)
            elif kind == "asr":
                try:
                    body = data.get("payload") if isinstance(data.get("payload"), dict) else data
                    clean = {k: v for k, v in body.items() if k != "type"}
                    asr_ev = AsrEvent.model_validate(_validate_robot_id(clean))
                except Exception as exc:
                    await push_error("invalid_asr", str(exc))
                    continue
                await spawn_bg(_run_asr(asr_ev))
            elif kind == "directive":
                try:
                    body = data.get("payload") if isinstance(data.get("payload"), dict) else data
                    clean = {k: v for k, v in body.items() if k != "type"}
                    directive = VisionDirective.model_validate(_validate_robot_id(clean))
                except Exception as exc:
                    await push_error("invalid_directive", str(exc))
                    continue
                await spawn_bg(_run_directive(directive), request_id=directive.request_id)
            else:
                await push_error("unknown_message_type", f"unsupported type: {kind!r}")
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        session.clear_async_feedback_handler(on_async_feedback)
        frame_ready.set()
        worker_task.cancel()
        for t in list(bg_tasks):
            t.cancel()
        await asyncio.gather(worker_task, *bg_tasks, return_exceptions=True)
