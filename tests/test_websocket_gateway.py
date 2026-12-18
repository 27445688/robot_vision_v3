"""Offline unit & integration tests for bidirectional WS /ws/v3/robot/{robot_id} gateway."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from edge_sender.stereo_sxs import build_stereo_packet
from edge_sender.ws_client import encode_bgr_to_jpeg, pack_stereo_packet_to_ws_binary
from vision_v3.config import (
    GalleryConfig,
    HostCalibrationConfig,
    IdentityThresholds,
    LiveCalibrationStore,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.gateway.http_api import create_app
from vision_v3.gateway.ws_protocol import pack_ws_binary_frame, unpack_ws_binary_frame
from vision_v3.session.manager import SessionManager


def _make_test_app(tmp_path: Path, *, async_semantic: bool = True):
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool={
            "stereo_depth": StereoDepthPoolConfig(target_hz=4.0, async_stereo=True),
        },
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=async_semantic),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    cal = LiveCalibrationStore(
        HostCalibrationConfig(identity=IdentityThresholds(face_min_votes=1, face_vote_window=2))
    )
    mgr = SessionManager(srv, calibration_store=cal)
    return create_app(mgr), mgr


def test_ws_binary_frame_pack_unpack_roundtrip() -> None:
    left = np.full((120, 160, 3), 120, dtype=np.uint8)
    right = np.full((120, 160, 3), 120, dtype=np.uint8)
    pkt = build_stereo_packet(
        robot_id="r_bin",
        frame_id=7,
        device_ts_ms=2500,
        left_bgr=left,
        right_bgr=right,
        doa_deg=12.5,
        doa_confidence=0.9,
        vad_active=True,
    )
    blob = pack_stereo_packet_to_ws_binary(pkt, jpeg_quality=80)
    header, jpeg = unpack_ws_binary_frame(blob)
    assert header["meta"]["robot_id"] == "r_bin"
    assert header["meta"]["frame_id"] == 7
    assert header["telemetry"]["doa_deg"] == 12.5
    assert jpeg[:2] == b"\xff\xd8"  # valid JPEG SOI marker


def test_ws_bidirectional_binary_telemetry_asr_directive_and_async_push(tmp_path: Path) -> None:
    app, mgr = _make_test_app(tmp_path, async_semantic=True)
    face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
    mgr.gallery_manager.register(tenant_id="default", face_id="u1", name="王小明", crops_bgr=[face_img, face_img])

    left = np.full((240, 320, 3), 120, dtype=np.uint8)
    right = np.full((240, 320, 3), 120, dtype=np.uint8)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/v3/robot/robot_ws_1") as ws:
            # 1. Ping / Pong
            ws.send_json({"type": "ping", "ts_ms": 12345})
            pong = ws.receive_json()
            assert pong["type"] == "pong" and pong["ts_ms"] == 12345

            # 2. Standalone telemetry uplink with ack
            ws.send_json(
                {
                    "type": "telemetry",
                    "ack": True,
                    "payload": {
                        "robot_id": "robot_ws_1",
                        "device_ts_ms": 2000,
                        "doa_deg": 0.0,
                        "doa_confidence": 0.95,
                        "vad_active": True,
                    },
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "telemetry_ack" and ack["device_ts_ms"] == 2000

            # 3. Zero-Base64 binary SxS stereo frame -> gaze_target + instant async vision_feedback push!
            pkt1 = build_stereo_packet(
                robot_id="robot_ws_1",
                frame_id=1,
                device_ts_ms=2000,
                left_bgr=left,
                right_bgr=right,
                doa_deg=0.0,
                doa_confidence=0.95,
                vad_active=True,
            )
            ws.send_bytes(pack_stereo_packet_to_ws_binary(pkt1))
            got = [ws.receive_json(), ws.receive_json()]
            by_type = {m["type"]: m for m in got}
            assert "gaze_target" in by_type and "vision_feedback" in by_type
            gaze_msg = by_type["gaze_target"]
            fb_msg = by_type["vision_feedback"]
            assert gaze_msg["gaze_target"]["target_name"] == "王小明"
            assert gaze_msg["gaze_target"]["distance_m"] is not None
            assert fb_msg["source"] == "async_frame"
            assert "visualllm_v2" in fb_msg["compat_v2"]

            # 4. Next frame must NOT duplicate the already-pushed async vision_feedback!
            pkt2 = build_stereo_packet(
                robot_id="robot_ws_1",
                frame_id=2,
                device_ts_ms=2066,
                left_bgr=left,
                right_bgr=right,
            )
            ws.send_bytes(pack_stereo_packet_to_ws_binary(pkt2))
            gaze2 = ws.receive_json()
            assert gaze2["type"] == "gaze_target"
            assert "feedback" not in gaze2
            assert "visualllm_v2" not in gaze2["compat_v2"]

            # 5. Text Base64 frame fallback
            b64_img = base64.b64encode(encode_bgr_to_jpeg(pkt2.sxs_bgr)).decode("ascii")
            ws.send_json(
                {
                    "type": "frame",
                    "meta": {
                        "robot_id": "robot_ws_1",
                        "frame_id": 3,
                        "device_ts_ms": 2132,
                        "layout": "sxs",
                        "width": pkt2.meta.width,
                        "height": pkt2.meta.height,
                    },
                    "image_jpeg_b64": b64_img,
                }
            )
            gaze3 = ws.receive_json()
            assert gaze3["type"] == "gaze_target" and gaze3["frame_id"] == 3

            # 6. ASR event over WS -> real-time vision_feedback push with local name binding
            ws.send_json(
                {
                    "type": "asr",
                    "payload": {
                        "robot_id": "robot_ws_1",
                        "utterance_id": "utt_ws_1",
                        "text": "你看看我手里这个杯子好看吗",
                        "is_final": True,
                        "ts_ms": 2150,
                    },
                }
            )
            asr_fb = ws.receive_json()
            assert asr_fb["type"] == "vision_feedback" and asr_fb["source"] == "asr"
            assert asr_fb["feedback"]["utterance_id"] == "utt_ws_1"
            assert "（王小明）" in asr_fb["feedback"]["semantic_answer"]

            # 7. Directive over WS -> directive_result
            ws.send_json(
                {
                    "type": "directive",
                    "payload": {
                        "robot_id": "robot_ws_1",
                        "request_id": "dir_ws_1",
                        "action": "ask_vision",
                        "question": "桌上有什么",
                        "ts_ms": 2200,
                    },
                }
            )
            dir_msg = ws.receive_json()
            assert dir_msg["type"] == "directive_result"
            assert dir_msg["result"]["ok"] is True
            assert dir_msg["result"]["feedback"]["request_id"] == "dir_ws_1"

            # 8. Malformed binary/JSON messages return structured error without closing socket
            ws.send_bytes(b"\x00\x00\x00\x05bad")
            err1 = ws.receive_json()
            assert err1["type"] == "error" and err1["code"] == "invalid_binary_frame"

            ws.send_json({"type": "telemetry", "payload": {"robot_id": "other_robot", "device_ts_ms": 2300}})
            err2 = ws.receive_json()
            assert err2["type"] == "error" and err2["code"] == "invalid_telemetry"

            # Socket is still alive after errors
            ws.send_json({"type": "ping", "ts_ms": 999})
            assert ws.receive_json()["type"] == "pong"

        # 9. After disconnect, session callback is cleanly cleared
        sess = mgr.get_or_create("robot_ws_1")
        assert sess._on_async_feedback is None


def test_ws_reconnect_does_not_clobber_active_session_handler(tmp_path: Path) -> None:
    app, mgr = _make_test_app(tmp_path, async_semantic=True)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/v3/robot/robot_reconn") as ws1:
            sess = mgr.get_or_create("robot_reconn")
            h1 = sess._on_async_feedback
            assert h1 is not None
            # Open replacement connection before old one finishes closing
            with client.websocket_connect("/ws/v3/robot/robot_reconn") as ws2:
                h2 = sess._on_async_feedback
                assert h2 is not None and h2 is not h1
                ws1.close()
                # Closing ws1 must NOT clear ws2's active callback!
                ws2.send_json({"type": "ping", "ts_ms": 1})
                assert ws2.receive_json()["type"] == "pong"
                assert sess._on_async_feedback is h2
        assert mgr.get_or_create("robot_reconn")._on_async_feedback is None
