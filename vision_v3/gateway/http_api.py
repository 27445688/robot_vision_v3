"""FastAPI Cloud Gateway exposing V3's 2-in-2-out contracts, hot calibration, and tenant galleries."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from vision_v3.contracts.messages import (
    AsrEvent,
    EmbeddedTelemetry,
    StereoFrameMeta,
    VisionDirective,
    export_json_schemas,
)
from vision_v3.core.types import StereoFrame
from vision_v3.gateway.auth import check_http_auth
from vision_v3.gateway.ws_protocol import (
    decode_jpeg_b64_to_bgr,
    handle_brain_websocket,
    handle_robot_websocket,
)
from vision_v3.ingest.livekit_camera import LiveCameras
from vision_v3.perception.stereo import split_sxs_stereo
from vision_v3.session.manager import SessionManager


class FrameIngestRequest(BaseModel):
    meta: StereoFrameMeta
    image_jpeg_b64: str = Field(..., min_length=8)


class FaceRegisterRequest(BaseModel):
    tenant_id: str = "default"
    face_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    crops_jpeg_b64: list[str] = Field(..., min_length=1)


class FaceDeleteRequest(BaseModel):
    tenant_id: str = "default"
    face_id: str = Field(..., min_length=1)


_PROTECTED_DOC_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


def _build_metrics_payload(mgr: SessionManager, cameras: LiveCameras) -> dict[str, Any]:
    sessions = mgr.list_sessions()
    total_frames = sum(int(s.get("frames_processed", 0)) for s in sessions)
    face_runs = sum(int(s.get("face_reid_runs", 0)) for s in sessions)
    face_skips = sum(int(s.get("face_reid_skips", 0)) for s in sessions)
    face_total = face_runs + face_skips
    return {
        "active_robots": len(sessions),
        "max_concurrent_robots": mgr.server_config.service.max_concurrent_robots,
        "frames_processed_total": total_frames,
        "face_reid_runs_total": face_runs,
        "face_reid_skips_total": face_skips,
        "face_reid_skip_rate": round(face_skips / face_total, 4) if face_total > 0 else 0.0,
        "gpu_pool": mgr.gpu_pool.stats(),
        "clock_summary": mgr.clock_recorder.summary(),
        "live_cameras": cameras.status(),
    }


def _render_prometheus_metrics(metrics: dict[str, Any]) -> str:
    lines = [
        "# HELP vision_v3_active_robots Active robot sessions connected to cloud gateway.",
        "# TYPE vision_v3_active_robots gauge",
        f"vision_v3_active_robots {metrics['active_robots']}",
        "# HELP vision_v3_frames_processed_total Total stereo/mono frames processed across active sessions.",
        "# TYPE vision_v3_frames_processed_total counter",
        f"vision_v3_frames_processed_total {metrics['frames_processed_total']}",
        "# HELP vision_v3_face_reid_runs_total Total FaceReID GPU passes executed.",
        "# TYPE vision_v3_face_reid_runs_total counter",
        f"vision_v3_face_reid_runs_total {metrics['face_reid_runs_total']}",
        "# HELP vision_v3_face_reid_skips_total Total FaceReID GPU passes skipped by identified-track gating.",
        "# TYPE vision_v3_face_reid_skips_total counter",
        f"vision_v3_face_reid_skips_total {metrics['face_reid_skips_total']}",
        "# HELP vision_v3_face_reid_skip_rate Fraction of person frames that skipped FaceReID.",
        "# TYPE vision_v3_face_reid_skip_rate gauge",
        f"vision_v3_face_reid_skip_rate {metrics['face_reid_skip_rate']}",
    ]
    for branch, bstats in (metrics.get("gpu_pool") or {}).items():
        if not isinstance(bstats, dict):
            continue
        lines.append(f'vision_v3_gpu_pool_queue_depth{{branch="{branch}"}} {bstats.get("queue_depth", 0)}')
        lines.append(f'vision_v3_gpu_pool_items_total{{branch="{branch}"}} {bstats.get("total_items", 0)}')
        lines.append(f'vision_v3_gpu_pool_dropped_total{{branch="{branch}"}} {bstats.get("dropped", 0)}')
        lines.append(f'vision_v3_gpu_pool_avg_batch_size{{branch="{branch}"}} {bstats.get("avg_batch_size", 0.0)}')
        lines.append(f'vision_v3_gpu_pool_last_infer_ms{{branch="{branch}"}} {bstats.get("last_infer_ms", 0.0)}')
    for stage, sstats in (metrics.get("clock_summary") or {}).items():
        if not isinstance(sstats, dict):
            continue
        for q_name, key in (("0.5", "p50_ms"), ("0.95", "p95_ms"), ("0.99", "p99_ms")):
            if key in sstats:
                lines.append(f'vision_v3_stage_latency_ms{{stage="{stage}",quantile="{q_name}"}} {sstats[key]}')
    return "\n".join(lines) + "\n"


def _decode_jpeg_b64_to_bgr(data_b64: str) -> np.ndarray:
    return decode_jpeg_b64_to_bgr(data_b64)


def create_app(manager: SessionManager | None = None) -> FastAPI:
    mgr = manager or SessionManager()
    cameras = LiveCameras(mgr)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(mgr.gpu_pool.warmup)
        try:
            cameras.start()
            yield
        finally:
            await cameras.aclose()
            await mgr.aclose()

    app = FastAPI(title="Robot Vision V3 Cloud Service", version="3.0.0-alpha.1", lifespan=_lifespan)
    app.state.manager = mgr

    @app.middleware("http")
    async def _optional_api_auth(request: Request, call_next: Any) -> Any:
        # Keep GET /health open for liveness probes; protect /api/v3/* and OpenAPI docs when token env is set
        path = request.url.path
        if path.startswith("/api/v3/") or path in _PROTECTED_DOC_PATHS:
            if not check_http_auth(request.headers, mgr.server_config.service.auth_token_env):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "unauthorized"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return mgr.health()

    @app.get("/api/v3/health/vlm")
    async def health_vlm() -> dict[str, Any]:
        return await mgr.semantic_service.health_check()

    @app.get("/api/v3/metrics", response_model=None)
    def metrics(format: str = "json") -> Any:  # noqa: A002
        payload = _build_metrics_payload(mgr, cameras)
        if format.strip().lower() in {"prometheus", "prom", "text"}:
            return PlainTextResponse(
                _render_prometheus_metrics(payload),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )
        return payload

    @app.get("/api/v3/schemas")
    def schemas() -> dict[str, Any]:
        return export_json_schemas()

    @app.get("/api/v3/sessions")
    def sessions() -> dict[str, Any]:
        return {"sessions": mgr.list_sessions()}

    @app.get("/api/v3/sessions/{robot_id}")
    def session_state(robot_id: str) -> dict[str, Any]:
        return mgr.get_or_create(robot_id).state_snapshot()

    # --- IN 1: Embedded Telemetry (DOA + Neck Pose) & Stereo Frame ---

    @app.post("/api/v3/embedded/telemetry")
    def ingest_telemetry(payload: EmbeddedTelemetry) -> dict[str, Any]:
        session = mgr.get_or_create(payload.robot_id)
        session.update_telemetry(payload)
        return {"ok": True, "robot_id": payload.robot_id, "device_ts_ms": payload.device_ts_ms}

    @app.post("/api/v3/embedded/frame")
    async def ingest_frame(payload: FrameIngestRequest) -> dict[str, Any]:
        try:
            bgr = _decode_jpeg_b64_to_bgr(payload.image_jpeg_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid_image_b64: {exc}") from exc
        if payload.meta.layout == "sxs":
            try:
                left_bgr, right_bgr = split_sxs_stereo(bgr)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            left_bgr, right_bgr = bgr, None

        frame = StereoFrame(
            robot_id=payload.meta.robot_id,
            frame_id=payload.meta.frame_id,
            device_ts_ms=payload.meta.device_ts_ms,
            received_ts_ms=int(time.time() * 1000),
            left_bgr=left_bgr,
            right_bgr=right_bgr,
            neck_yaw_deg=payload.meta.neck_yaw_deg,
            neck_pitch_deg=payload.meta.neck_pitch_deg,
            head_moving=payload.meta.head_moving,
        )
        session = mgr.get_or_create(payload.meta.robot_id)
        step = await session.process_frame(frame)
        return {
            "gaze_target": step.gaze_command.model_dump() if session.sends_positions else None,
            "feedback": step.feedback.model_dump() if step.feedback else None,
            "compat_v2": step.compat_v2,
            "clock": step.clock_record,
        }

    # --- IN 2: Brain ASR Event & Directives ---

    @app.post("/api/v3/brain/asr")
    async def ingest_asr(payload: AsrEvent) -> dict[str, Any]:
        session = mgr.get_or_create(payload.robot_id)
        feedback = await session.handle_asr(payload)
        return {
            "ok": True,
            "triggered": feedback is not None,
            "feedback": feedback.model_dump() if feedback else None,
        }

    @app.post("/api/v3/brain/directive")
    async def ingest_directive(payload: VisionDirective) -> dict[str, Any]:
        session = mgr.get_or_create(payload.robot_id)
        return await session.handle_directive(payload)

    # --- Host Calibration Hot-Reload (no GPU engine rebuild needed) ---

    @app.get("/api/v3/calibration")
    def get_calibration() -> dict[str, Any]:
        return {
            "version": mgr.calibration_store.version,
            "calibration": mgr.calibration_store.current.model_dump(),
        }

    @app.patch("/api/v3/calibration")
    def patch_calibration(patch: dict[str, Any]) -> dict[str, Any]:
        try:
            ver = mgr.calibration_store.patch(patch)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"version": ver, "calibration": mgr.calibration_store.current.model_dump()}

    # --- Multi-Tenant Face Gallery Management ---

    @app.get("/api/v3/gallery/{tenant_id}/people")
    def list_people(tenant_id: str) -> dict[str, Any]:
        return {"tenant_id": tenant_id, "people": mgr.gallery_manager.gallery_for(tenant_id).list_people()}

    @app.post("/api/v3/gallery/register")
    def register_face(payload: FaceRegisterRequest) -> dict[str, Any]:
        try:
            crops = [_decode_jpeg_b64_to_bgr(item) for item in payload.crops_jpeg_b64]
            result = mgr.gallery_manager.register(
                tenant_id=payload.tenant_id,
                face_id=payload.face_id,
                name=payload.name,
                crops_bgr=crops,
            )
            return {"ok": True, "result": result}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v3/gallery/delete")
    def delete_face(payload: FaceDeleteRequest) -> dict[str, Any]:
        result = mgr.gallery_manager.delete(tenant_id=payload.tenant_id, face_id=payload.face_id)
        return {"ok": True, "result": result}

    # --- Bidirectional Real-Time Robot & Brain WebSockets ---

    @app.websocket("/ws/v3/robot/{robot_id}")
    async def robot_websocket(websocket: WebSocket, robot_id: str) -> None:
        await handle_robot_websocket(websocket, robot_id, mgr)

    @app.websocket("/ws/v3/brain/{robot_id}")
    async def brain_websocket(websocket: WebSocket, robot_id: str) -> None:
        await handle_brain_websocket(websocket, robot_id, mgr)

    return app
