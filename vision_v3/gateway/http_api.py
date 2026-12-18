"""FastAPI Cloud Gateway exposing V3's 2-in-2-out contracts, hot calibration, and tenant galleries."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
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


def _decode_jpeg_b64_to_bgr(data_b64: str) -> np.ndarray:
    return decode_jpeg_b64_to_bgr(data_b64)


def create_app(manager: SessionManager | None = None) -> FastAPI:
    mgr = manager or SessionManager()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(mgr.gpu_pool.warmup)
        try:
            yield
        finally:
            await mgr.aclose()

    app = FastAPI(title="Robot Vision V3 Cloud Service", version="3.0.0-alpha.1", lifespan=_lifespan)
    app.state.manager = mgr

    @app.middleware("http")
    async def _optional_api_auth(request: Request, call_next: Any) -> Any:
        # Keep GET /health open for liveness probes & launcher scripts; protect all /api/v3/* when token env is set
        if request.url.path.startswith("/api/v3/"):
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
            "gaze_target": step.gaze_command.model_dump(),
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
