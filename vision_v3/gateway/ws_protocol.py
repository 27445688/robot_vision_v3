"""Bidirectional WebSocket gateway protocol for ``WS /ws/v3/robot/{robot_id}``.

Supports high-frequency (15-30 Hz) embedded uplink and real-time cloud downlink:
  - Binary uplink frame (zero Base64 overhead):
      ``[4-byte big-endian uint32 header_len][UTF-8 JSON header][raw JPEG bytes]``
      where JSON header is ``{"meta": StereoFrameMeta, "telemetry"?: EmbeddedTelemetry}``
      (or flat ``StereoFrameMeta`` fields).
  - Text JSON uplink messages (keyed by ``"type"``):
      ``telemetry``, ``frame`` (Base64 fallback), ``asr``, ``directive``, ``ping``.
  - Real-time serialized downlink pushes:
      ``gaze_target`` (fast layer, 15-30 Hz, unless ``attention.send_gaze_target`` is switched off),
      ``vision_feedback`` (instant async Qwen4 push on scene_change/wave/expression/ASR without
      waiting for the next frame),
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

from vision_v3.attention.engine import AttentionDecision
from vision_v3.contracts.messages import (
    AsrEvent,
    EmbeddedTelemetry,
    StereoFrameMeta,
    VisionDirective,
    VisionFeedback,
)
from vision_v3.core.types import StereoFrame, WorldSnapshot
from vision_v3.gateway.auth import check_ws_auth
from vision_v3.perception.stereo import split_sxs_stereo
from vision_v3.semantic.marks import choose_marks
from vision_v3.session.manager import SessionManager
from vision_v3.session.robot_session import RobotSession

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover - optional dependency
    _cv2 = None  # type: ignore[assignment]

MAX_BINARY_HEADER_BYTES = 65536
MAX_BG_TASKS_PER_CONN = 16
MAX_DEDUP_KEYS = 256
WS_SEND_TIMEOUT_S = 2.0
_GAZE_DIRECTIVE_ACTIONS = frozenset({"look_at", "release_gaze", "cancel_directive"})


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


def _positions_message(
    session: RobotSession, snapshot: WorldSnapshot, attention: AttentionDecision, source: str
) -> dict[str, Any]:
    """Whom V3 follows and where everybody is in this frame, the same for the robot and the brain."""
    message: dict[str, Any] = {
        "type": "gaze_target",
        "robot_id": session.robot_id,
        "frame_id": snapshot.frame.frame_id,
        "gaze_target": attention.command.model_dump(),
    }
    if source == "directive":
        message["source"] = source
    else:
        message["compat_v2"] = session.compat_payloads(snapshot, attention)
    return message


async def handle_robot_websocket(
    websocket: WebSocket,
    robot_id: str,
    mgr: SessionManager,
    *,
    send_timeout_s: float = WS_SEND_TIMEOUT_S,
) -> None:
    """Serve a bidirectional WebSocket session for one desktop robot."""
    if not check_ws_auth(websocket, mgr.server_config.service.auth_token_env):
        await websocket.close(code=4401, reason="unauthorized")
        return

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
    local_directive_ids: set[str] = set()
    local_gaze_directive_ids: set[str] = set()
    bg_tasks: set[asyncio.Task[Any]] = set()

    # Latest-frame-wins 1-slot mailbox so slow GPU spikes drop stale frames instead of queueing lag
    latest_frame_slot: dict[str, Any] = {"item": None, "dropped": 0}
    frame_ready = asyncio.Event()
    own_frame: StereoFrame | None = None  # the frame received here that is being processed right now
    latest_result_slot: dict[str, Any] = {"item": None}
    result_ready = asyncio.Event()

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
        try:
            async with asyncio.timeout(send_timeout_s):
                async with send_lock:
                    if closed:
                        return False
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

    async def on_external_feedback(snapshot: WorldSnapshot | None, fb: VisionFeedback, source: str) -> None:
        # Forward Brain/HTTP-originated ASR & directive feedback to the connected robot without duplicating local directives
        if source == "async_frame":
            return
        if source == "directive" and fb.request_id and fb.request_id in local_directive_ids:
            return
        await push_feedback(snapshot, fb, source=source)

    async def on_external_gaze(snapshot: WorldSnapshot, attention: AttentionDecision, source: str) -> None:
        if not session.sends_positions:
            return
        # Frames this connection sent are answered by frame_worker; all others are pushed from here
        if source == "frame" and snapshot.frame is not own_frame:
            latest_result_slot["item"] = (snapshot, attention)
            result_ready.set()
        # Immediately push gaze_target to the robot when Brain/HTTP issues a look_at/release_gaze directive
        if source != "directive":
            return
        req_id = attention.command.request_id
        if req_id is not None:
            if req_id in local_gaze_directive_ids:
                return
        elif local_gaze_directive_ids:
            return
        await safe_send(_positions_message(session, snapshot, attention, source))

    async def result_worker() -> None:
        """Positions for every frame that reached V3 another way, e.g. from its own LiveKit camera."""
        while not closed:
            await result_ready.wait()
            result_ready.clear()
            item, latest_result_slot["item"] = latest_result_slot["item"], None
            if item is None:
                continue
            snapshot, attention = item
            await safe_send(_positions_message(session, snapshot, attention, "frame"))

    session.set_async_feedback_handler(on_async_feedback)
    session.add_feedback_listener(on_external_feedback)
    session.add_gaze_listener(on_external_gaze)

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
        nonlocal own_frame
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
                own_frame = frame
                try:
                    step = await session.process_frame(frame)
                except Exception as exc:
                    await push_error("frame_process_error", str(exc))
                    continue

                if not session.sends_positions:
                    if step.feedback is not None:
                        seen = session.frame_ring.get_by_frame_id(step.feedback.frame_id) or step.snapshot
                        await push_feedback(seen, step.feedback, source="async_frame")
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
        local_directive_ids.add(directive.request_id)
        is_gaze_dir = directive.action in _GAZE_DIRECTIVE_ACTIONS
        if is_gaze_dir:
            local_gaze_directive_ids.add(directive.request_id)
        try:
            res = await session.handle_directive(directive)
            await safe_send({"type": "directive_result", "robot_id": rid, "result": res})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await push_error("directive_error", str(exc), request_id=directive.request_id)
        finally:
            local_directive_ids.discard(directive.request_id)
            if is_gaze_dir:
                local_gaze_directive_ids.discard(directive.request_id)

    worker_task = asyncio.create_task(frame_worker())
    result_task = asyncio.create_task(result_worker())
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
        session.remove_feedback_listener(on_external_feedback)
        session.remove_gaze_listener(on_external_gaze)
        frame_ready.set()
        worker_task.cancel()
        result_task.cancel()
        for t in list(bg_tasks):
            t.cancel()
        await asyncio.gather(worker_task, result_task, *bg_tasks, return_exceptions=True)


def _compact_gaze_summary(
    robot_id: str,
    snapshot: WorldSnapshot,
    attention: AttentionDecision,
    *,
    source: str,
) -> dict[str, Any]:
    """Build lightweight Brain-oriented gaze & presence summary (no heavy raw frame/keypoints)."""
    frame = snapshot.frame
    labels = {m.person_id: m.label for m in choose_marks(snapshot.people, frame.width, frame.height)}
    people_summary = [
        {
            "person_id": p.person_id,
            "name": p.name if p.identity_state == "identified" else None,
            "label": labels.get(p.person_id),
            "identity_state": p.identity_state,
            "distance_m": round(p.distance_m, 3) if p.distance_m is not None else None,
            "held_objects": list(p.held_objects),
            "facing_robot": p.facing_robot,
            "lip_speaking": p.lip_speaking,
            "is_waving": p.is_waving,
            "liveness_ok": p.liveness_ok,
        }
        for p in snapshot.people
    ]
    return {
        "type": "gaze_summary",
        "robot_id": robot_id,
        "frame_id": snapshot.frame.frame_id,
        "source": source,
        "gaze_target": attention.command.without_positions(),
        "people_count": len(people_summary),
        "people": people_summary,
        "events": list(attention.events),
    }


def _parse_gaze_summary_hz(websocket: Any, default_hz: float = 2.0) -> float:
    qparams = getattr(websocket, "query_params", None)
    if qparams is None:
        return default_hz
    raw = qparams.get("gaze_summary_hz")
    if raw is None:
        return default_hz
    try:
        val = float(raw)
        if not np.isfinite(val):
            return default_hz
        return max(0.0, min(30.0, val))
    except (TypeError, ValueError):
        return default_hz


async def handle_brain_websocket(
    websocket: WebSocket,
    robot_id: str,
    mgr: SessionManager,
    *,
    default_gaze_summary_hz: float = 2.0,
    send_timeout_s: float = WS_SEND_TIMEOUT_S,
) -> None:
    """Serve a dedicated bidirectional Brain channel ``WS /ws/v3/brain/{robot_id}``.

    Allows the LLM/Dialog Brain backend to connect independently of the embedded robot:
      - Uplink: ``asr``, ``directive``, ``get_state``, ``ping``
      - Downlink: real-time ``vision_feedback`` (from scene_change/wave/expr/ASR/directive),
        ``gaze_target`` for every frame, as on the robot channel, non-blocking change-driven +
        rate-capped ``gaze_summary``, ``directive_result``,
        ``asr_ack``, ``session_state``, ``pong``, ``error``.
    """
    if not check_ws_auth(websocket, mgr.server_config.service.auth_token_env):
        await websocket.close(code=4401, reason="unauthorized")
        return

    rid = robot_id.strip()
    if not rid:
        await websocket.close(code=1008, reason="robot_id must be non-empty")
        return

    try:
        session = mgr.get_or_create(rid)
    except RuntimeError as exc:
        await websocket.close(code=1013, reason=str(exc))
        return

    summary_hz = _parse_gaze_summary_hz(websocket, default_hz=default_gaze_summary_hz)
    summary_interval_s = (1.0 / summary_hz) if summary_hz > 0.0 else float("inf")

    await websocket.accept()
    send_lock = asyncio.Lock()
    closed = False
    pushed_keys_order: deque[tuple[Any, ...]] = deque()
    pushed_keys_set: set[tuple[Any, ...]] = set()
    local_directive_ids: set[str] = set()
    bg_tasks: set[asyncio.Task[Any]] = set()

    # Only the newest frame waits here, so a slow link to the brain loses frames instead of delaying them
    latest_gaze_slot: dict[str, Any] = {"item": None}
    gaze_ready = asyncio.Event()
    last_sent_sig: tuple[Any, ...] | None = None
    last_sent_mono: float = 0.0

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
        try:
            async with asyncio.timeout(send_timeout_s):
                async with send_lock:
                    if closed:
                        return False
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

    async def on_brain_feedback(snapshot: WorldSnapshot | None, fb: VisionFeedback, source: str) -> None:
        if source == "directive" and fb.request_id and fb.request_id in local_directive_ids:
            return
        await push_feedback(snapshot, fb, source=source)

    def on_brain_gaze(snapshot: WorldSnapshot, attention: AttentionDecision, source: str) -> None:
        # Pure O(1) non-blocking enqueue; never awaits network I/O inside RobotSession.process_frame()
        if closed:
            return
        latest_gaze_slot["item"] = (snapshot, attention, source)
        gaze_ready.set()

    async def gaze_summary_worker() -> None:
        nonlocal last_sent_sig, last_sent_mono
        while not closed:
            await gaze_ready.wait()
            while not closed:
                item = latest_gaze_slot["item"]
                if item is None:
                    gaze_ready.clear()
                    break
                latest_gaze_slot["item"] = None
                snap, attn, src = item
                if session.sends_positions and not await safe_send(_positions_message(session, snap, attn, src)):
                    break
                cmd = attn.command
                sig = (
                    cmd.target_person_id,
                    cmd.target_name,
                    cmd.mode,
                    cmd.state,
                    len(snap.people),
                    tuple(attn.events),
                )
                now = time.monotonic()
                changed = (src == "directive") or (sig != last_sent_sig)
                due = (now - last_sent_mono) >= summary_interval_s
                if not changed and not due:
                    continue
                payload = _compact_gaze_summary(rid, snap, attn, source=src)
                if await safe_send(payload):
                    last_sent_sig = sig
                    last_sent_mono = now
                else:
                    break

    def _validate_robot_id(payload_dict: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload_dict)
        if not out.get("robot_id"):
            out["robot_id"] = rid
        elif str(out["robot_id"]).strip() != rid:
            raise ValueError(f"robot_id mismatch: path={rid!r}, payload={out['robot_id']!r}")
        return out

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
        local_directive_ids.add(directive.request_id)
        try:
            res = await session.handle_directive(directive)
            await safe_send({"type": "directive_result", "robot_id": rid, "result": res})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await push_error("directive_error", str(exc), request_id=directive.request_id)
        finally:
            local_directive_ids.discard(directive.request_id)

    session.add_feedback_listener(on_brain_feedback)
    session.add_gaze_listener(on_brain_gaze)
    gaze_task = asyncio.create_task(gaze_summary_worker())

    try:
        # Immediately push current session snapshot so newly connected Brain syncs state cleanly
        await safe_send({"type": "session_state", "robot_id": rid, "state": session.state_snapshot()})

        while True:
            msg = await websocket.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                break
            recv_ms = int(time.time() * 1000)

            if msg.get("bytes") is not None:
                await push_error("unsupported_binary", "brain channel accepts JSON text messages only")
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
            elif kind == "get_state":
                await safe_send({"type": "session_state", "robot_id": rid, "state": session.state_snapshot()})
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
                await push_error("unknown_message_type", f"unsupported type on brain channel: {kind!r}")
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        session.remove_feedback_listener(on_brain_feedback)
        session.remove_gaze_listener(on_brain_gaze)
        gaze_ready.set()
        gaze_task.cancel()
        for t in list(bg_tasks):
            t.cancel()
        await asyncio.gather(gaze_task, *bg_tasks, return_exceptions=True)
