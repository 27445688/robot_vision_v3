"""End-to-end tests: FastAPI Gateway routes, hot calibration, CLI, and multi-robot concurrency."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image

from benchmarks.bench_concurrency import run_benchmark
from edge_sender.stereo_sxs import pack_sxs_stereo
from vision_v3.__main__ import main as cli_main
from vision_v3.config import (
    GalleryConfig,
    LiveCalibrationStore,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    load_calibration_config,
    load_robot_registry,
    load_server_config,
)
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry, StereoFrameMeta, VisionDirective
from vision_v3.gateway.http_api import FrameIngestRequest, RememberFaceRequest, create_app
from vision_v3.session.manager import SessionManager


def _jpeg_b64(bgr: np.ndarray) -> str:
    rgb = bgr[:, :, ::-1]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _route_endpoint(app, path: str, method: str):
    for route in app.routes:
        if getattr(route, "path", None) == path and method.upper() in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"route {method} {path} not found")


def test_configs_and_cli_schema_export(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    assert load_server_config(root / "config/server.json").service.port == 8780
    assert load_calibration_config(root / "config/calibration.json").attention.doa_cone_deg == 22.0
    assert "robot_a" in load_robot_registry(root / "config/robots.example.json").robots

    out_schema = tmp_path / "v3_schemas.json"
    rc = cli_main(["export-schema", "--output", str(out_schema)])
    assert rc == 0
    schemas = json.loads(out_schema.read_text(encoding="utf-8"))
    assert {"EmbeddedTelemetry", "AsrEvent", "GazeTargetCommand", "VisionFeedback"} <= set(schemas)


def test_end_to_end_gateway_flow_with_hot_calibration_and_gallery(tmp_path: Path) -> None:
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    mgr = SessionManager(srv, calibration_store=LiveCalibrationStore())
    app = create_app(mgr)
    try:
        remember_ep = _route_endpoint(app, "/api/v3/faces/{tenant_id}", "POST")
        people_ep = _route_endpoint(app, "/api/v3/faces/{tenant_id}", "GET")
        forget_ep = _route_endpoint(app, "/api/v3/faces/{tenant_id}/{name}", "DELETE")
        tel_ep = _route_endpoint(app, "/api/v3/embedded/telemetry", "POST")
        frm_ep = _route_endpoint(app, "/api/v3/embedded/frame", "POST")
        asr_ep = _route_endpoint(app, "/api/v3/brain/asr", "POST")
        dir_ep = _route_endpoint(app, "/api/v3/brain/directive", "POST")
        cal_ep = _route_endpoint(app, "/api/v3/calibration", "PATCH")
        health_ep = _route_endpoint(app, "/health", "GET")
        health_vlm_ep = _route_endpoint(app, "/api/v3/health/vlm", "GET")

        # 1. Hot-reload calibration threshold without rebuilding GPU engines
        cal_resp = cal_ep({"identity": {"face_min_votes": 1, "face_vote_window": 2}})
        assert cal_resp["version"] == 2
        assert cal_resp["calibration"]["identity"]["face_min_votes"] == 1

        # 2. Remember a face from photos
        face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
        photos = RememberFaceRequest(name="王小明", photos_jpeg_b64=[_jpeg_b64(face_img), _jpeg_b64(face_img)])
        assert remember_ep("default", photos) == {"ok": True, "name": "王小明", "views": 2}
        assert [person["name"] for person in people_ep("default")["people"]] == ["王小明"]
        with pytest.raises(HTTPException, match="400"):
            remember_ep("default", RememberFaceRequest(name="【1】", photos_jpeg_b64=[_jpeg_b64(face_img)]))

        # 3. Embedded sends DOA telemetry + SxS stereo frame
        tel_ep(
            EmbeddedTelemetry(
                robot_id="robot_a",
                device_ts_ms=2000,
                neck_yaw_deg=0.0,
                doa_deg=0.0,
                doa_confidence=0.95,
                vad_active=True,
            )
        )
        left = np.full((240, 320, 3), 120, dtype=np.uint8)
        right = np.full((240, 320, 3), 120, dtype=np.uint8)
        frame = FrameIngestRequest(
            meta=StereoFrameMeta(
                robot_id="robot_a",
                frame_id=1,
                device_ts_ms=2000,
                layout="sxs",
                width=640,
                height=240,
            ),
            image_jpeg_b64=_jpeg_b64(pack_sxs_stereo(left, right)),
        )
        frame_resp = asyncio.run(frm_ep(frame))
        assert frame_resp["gaze_target"]["target_name"] == "王小明"
        assert frame_resp["gaze_target"]["distance_m"] is not None
        assert frame_resp["compat_v2"]["vision_people"]["type"] == "vision.people"

        # 4. Brain forwards ASR -> triggers ASR-aligned unified VLM feedback
        asr_resp = asyncio.run(
            asr_ep(
                AsrEvent(
                    robot_id="robot_a",
                    utterance_id="utt_e2e_1",
                    text="你看看我手里这个杯子好看吗",
                    is_final=True,
                    ts_ms=2020,
                )
            )
        )
        assert asr_resp["triggered"] is True
        assert asr_resp["feedback"]["utterance_id"] == "utt_e2e_1"
        assert "（王小明）" in asr_resp["feedback"]["semantic_answer"]

        # 5. Brain sends ask_vision directive
        dir_resp = asyncio.run(
            dir_ep(
                VisionDirective(
                    robot_id="robot_a",
                    request_id="req_ask_1",
                    action="ask_vision",
                    question="桌上有什么",
                    ts_ms=2100,
                )
            )
        )
        assert dir_resp["ok"] is True and dir_resp["feedback"]["request_id"] == "req_ask_1"

        # 6. Positions can be switched off again while the service is running
        cal_ep({"attention": {"send_gaze_target": False}})
        frame_resp = asyncio.run(frm_ep(frame))
        assert frame_resp["gaze_target"] is None and "vision_people" not in frame_resp["compat_v2"]

        assert forget_ep("default", "王小明")["ok"] is True and people_ep("default")["people"] == []
        with pytest.raises(HTTPException, match="404"):
            forget_ep("default", "王小明")

        # 7. Health, VLM readiness probe & 6-stage clock metrics populated
        health = health_ep()
        assert health["status"] == "ok"
        assert health["active_robots"] == 1
        assert health["clock_summary"]["total_ms"]["count"] >= 2

        vlm_health = asyncio.run(health_vlm_ep())
        assert vlm_health["ok"] is True
        assert vlm_health["transport"] == "fake"
    finally:
        asyncio.run(mgr.aclose())


def test_offline_multi_robot_concurrency_benchmark() -> None:
    report = asyncio.run(run_benchmark(num_robots=8, frames_per_robot=6))
    assert report["total_frames"] == 48
    assert report["aggregate_fps"] > 20.0
    assert report["gpu_pool"]["det_pose"]["avg_batch_size"] > 1.5
    assert report["clock_summary"]["batch_queue_ms"]["count"] >= 48
