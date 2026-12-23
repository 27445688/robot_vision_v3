"""Tests for single-stream monocular RGB architecture (1280x720 default + arbitrary resolutions)
and the real RGB video replay & backtest engine.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import numpy as np

from benchmarks.replay_video import run_video_replay
from vision_v3.config import (
    MonocularThresholds,
    StereoCameraProfile,
    StereoDepthPoolConfig,
    load_calibration_config,
    load_robot_registry,
    load_server_config,
)
from vision_v3.core.types import Box, Detection3D, HeadPose, Keypoints133, Person3D, StereoFrame
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.perception.fusion import PersonFaceReIDFusion
from vision_v3.perception.monocular import MonoDistanceSmoother, estimate_person_distance_mono
from vision_v3.perception.stereo import scaled_intrinsics
from vision_v3.perception.wholebody_geometry import associate_held_objects_3d


def _make_keypoints(
    *,
    cx: float,
    top_y: float,
    scale: float,
    right_wrist: tuple[float, float] | None = None,
) -> Keypoints133:
    """Build synthetic RTMW-133 keypoints centered at (cx, top_y) with pixel scale factor."""
    arr = np.zeros((133, 3), dtype=np.float32)
    # Body shoulders (5, 6), elbows (7, 8), wrists (9, 10)
    sh_half = 190.0 * scale  # 380 px * scale -> at fx=960, 0.38m -> z = 1.0 / scale
    sh_y = top_y + 180.0 * scale
    arr[0] = [cx, top_y + 70.0 * scale, 0.95]
    arr[5] = [cx - sh_half, sh_y, 0.95]
    arr[6] = [cx + sh_half, sh_y, 0.95]
    arr[7] = [cx - sh_half * 1.1, sh_y + 110.0 * scale, 0.90]
    arr[8] = [cx + sh_half * 1.1, sh_y + 110.0 * scale, 0.90]
    arr[9] = [cx - sh_half * 1.15, sh_y + 190.0 * scale, 0.90]
    if right_wrist is not None:
        arr[10] = [right_wrist[0], right_wrist[1], 0.95]
    else:
        arr[10] = [cx + sh_half * 1.15, sh_y + 190.0 * scale, 0.90]

    # Face68 starts at index 23:
    # outer eyes: 36 (left), 45 (right) -> span = 95 px * scale -> at fx=960, 0.095m -> z = 0.96 / scale
    # brows: 19, 24; chin: 8 -> vertical span = 135 px * scale -> at fy=960, 0.135m -> z = 0.96 / scale
    eye_y = top_y + 55.0 * scale
    eye_half = 47.5 * scale
    arr[23 + 36] = [cx - eye_half, eye_y, 0.95]
    arr[23 + 45] = [cx + eye_half, eye_y, 0.95]
    arr[23 + 19] = [cx - eye_half * 0.5, eye_y - 20.0 * scale, 0.95]
    arr[23 + 24] = [cx + eye_half * 0.5, eye_y - 20.0 * scale, 0.95]
    arr[23 + 8] = [cx, eye_y - 20.0 * scale + 135.0 * scale, 0.95]

    # Right hand 21 keypoints start at index 112 (placed around right wrist if given)
    if right_wrist is not None:
        wx, wy = right_wrist
        for k in range(21):
            arr[112 + k] = [wx + (k % 5) * 2.0, wy - (k // 5) * 3.0, 0.90]
    return Keypoints133(points=arr)


def test_5090_mono_rgb_config_and_disabled_stereo_pool() -> None:
    root = Path(__file__).resolve().parents[1]
    srv = load_server_config(root / "config" / "server.5090_mono_rgb.json")
    assert srv.gpu_pool.stereo_depth.backend == "disabled"
    assert srv.gpu_pool.det_pose.backend == "tensorrt"
    assert srv.gpu_pool.face_reid.backend == "tensorrt"
    assert srv.service.auth_token_env == "VISION_V3_API_TOKEN"

    # Build an offline pool with fake DetPose/FaceReID + disabled StereoDepth
    offline_srv = load_server_config(root / "config" / "server.json")
    mono_gpu_cfg = offline_srv.gpu_pool.model_copy(
        update={"stereo_depth": StereoDepthPoolConfig(backend="disabled")}
    )
    pool = SharedGpuInferencePool(mono_gpu_cfg)
    try:
        assert pool.stereo_backend is None
        assert pool.stereo_batcher is None
        pool.warmup()

        frame_720p = StereoFrame(
            robot_id="robot_a",
            frame_id=1,
            device_ts_ms=1000,
            received_ts_ms=1005,
            left_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
            right_bgr=None,
        )
        profile = StereoCameraProfile()  # defaults to 1280x720
        assert (profile.eye_width, profile.eye_height) == (1280, 720)

        out = asyncio.run(pool.infer_frame(frame_720p, profile, run_stereo=True))
        assert out.stereo_depth is None
        assert out.det_pose is not None
        stats = pool.stats()
        assert stats["stereo_depth"]["enabled"] is False
        assert stats["stereo_depth"]["backend"] == "disabled"
    finally:
        pool.close()


def test_scaled_intrinsics_adapts_720p_1080p_480p_and_portrait() -> None:
    profile = StereoCameraProfile()  # 1280x720, fx=fy=960, cx=640, cy=360

    # 1280x720 native
    assert scaled_intrinsics(profile, frame_width=1280, frame_height=720) == (960.0, 960.0, 640.0, 360.0)

    # 1920x1080 (1.5x)
    fx, fy, cx, cy = scaled_intrinsics(profile, frame_width=1920, frame_height=1080)
    assert (fx, fy, cx, cy) == (1440.0, 1440.0, 960.0, 540.0)

    # 640x480 (long edge 640/1280 = 0.5x, preserves square pixels fx==fy!)
    fx, fy, cx, cy = scaled_intrinsics(profile, frame_width=640, frame_height=480)
    assert fx == fy == 480.0
    assert (cx, cy) == (320.0, 240.0)

    # 720x1280 vertical portrait (long edge 1280/1280 = 1.0x, no 3.16x aspect distortion!)
    fx, fy, cx, cy = scaled_intrinsics(profile, frame_width=720, frame_height=1280)
    assert fx == fy == 960.0
    assert (cx, cy) == (360.0, 640.0)


def test_monocular_distance_prior_and_ema_smoother() -> None:
    profile = StereoCameraProfile()  # 1280x720, fx=fy=960
    thr = MonocularThresholds()

    # Person at ~0.96m in 1280x720 (scale=1.0) vs half-size person at ~1.92m (scale=0.5)
    near_person = Person3D(
        person_id="p_near",
        body_track_id=None,
        body_box=Box(380, 100, 900, 700),
        confidence=0.95,
        keypoints=_make_keypoints(cx=640.0, top_y=120.0, scale=1.0),
        head_pose=HeadPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, facing_robot=True, confidence=0.95),
    )
    far_person = Person3D(
        person_id="p_far",
        body_track_id=None,
        body_box=Box(510, 180, 770, 500),
        confidence=0.95,
        keypoints=_make_keypoints(cx=640.0, top_y=180.0, scale=0.5),
        head_pose=HeadPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, facing_robot=True, confidence=0.95),
    )
    z_near = estimate_person_distance_mono(
        near_person, profile, frame_width=1280, frame_height=720, thresholds=thr
    )
    z_far = estimate_person_distance_mono(
        far_person, profile, frame_width=1280, frame_height=720, thresholds=thr
    )
    assert z_near is not None and 0.85 <= z_near <= 1.10
    assert z_far is not None and 1.75 <= z_far <= 2.15
    assert z_far > z_near * 1.8

    # Same near person scaled down to 640x480 should yield the same metric distance!
    near_480p = Person3D(
        person_id="p_near_480p",
        body_track_id=None,
        body_box=Box(190, 65, 450, 465),
        confidence=0.95,
        keypoints=_make_keypoints(cx=320.0, top_y=80.0, scale=0.5),
        head_pose=HeadPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, facing_robot=True, confidence=0.95),
    )
    z_480p = estimate_person_distance_mono(
        near_480p, profile, frame_width=640, frame_height=480, thresholds=thr
    )
    assert z_480p is not None and abs(z_480p - z_near) < 0.05

    # Turned-away person (no face68 confidence -> falls back cleanly to shoulders)
    back_kps = _make_keypoints(cx=640.0, top_y=120.0, scale=0.5)
    back_kps.points[23:91, 2] = 0.0
    back_person = Person3D(
        person_id="p_back",
        body_track_id=None,
        body_box=Box(510, 180, 770, 500),
        confidence=0.95,
        keypoints=back_kps,
    )
    z_back = estimate_person_distance_mono(
        back_person, profile, frame_width=1280, frame_height=720, thresholds=thr
    )
    assert z_back is not None and 1.70 <= z_back <= 2.15

    # EMA smoother reduces single-frame jitter and prunes departed tracks
    smoother = MonoDistanceSmoother()
    v1 = smoother.update("p1", 1.00, alpha=0.35)
    v2 = smoother.update("p1", 1.50, alpha=0.35)
    assert v1 == 1.0
    assert 1.15 <= v2 <= 1.20
    smoother.prune(set())
    assert smoother.update("p1", 2.00, alpha=0.35) == 2.0


def test_monocular_held_object_association_excludes_furniture() -> None:
    profile = StereoCameraProfile()
    kps = _make_keypoints(cx=640.0, top_y=120.0, scale=0.6, right_wrist=(760.0, 340.0))
    person = Person3D(
        person_id="person_1",
        body_track_id=None,
        body_box=Box(480, 110, 820, 680),
        confidence=0.95,
        keypoints=kps,
    )
    cup_in_hand = Detection3D(label="cup", confidence=0.92, box=Box(745, 305, 800, 375))
    dining_table = Detection3D(label="dining table", confidence=0.88, box=Box(100, 330, 1180, 710))
    far_bottle = Detection3D(label="bottle", confidence=0.90, box=Box(120, 300, 175, 420))

    associate_held_objects_3d(
        [person],
        [cup_in_hand, dining_table, far_bottle],
        depth_map_m=None,
        profile=profile,
        frame_width=1280,
        frame_height=720,
        mono_thresholds=MonocularThresholds(),
    )
    assert cup_in_hand.owner_person_id == "person_1"
    assert person.held_objects == ["cup"]
    assert dining_table.owner_person_id is None
    assert far_bottle.owner_person_id is None


def test_velocity_tracker_recovers_fast_desktop_motion() -> None:
    cal = load_calibration_config(Path(__file__).resolve().parents[1] / "config" / "calibration.json")
    fusion = PersonFaceReIDFusion()

    # Trackless detections moving rapidly rightward so frame-to-frame IoU drops below 0.30
    x_positions = [100.0, 170.0, 260.0, 360.0]
    assigned_ids: list[str] = []
    for idx, x1 in enumerate(x_positions):
        p = Person3D(
            person_id=f"tmp_{idx}",
            body_track_id=None,
            body_box=Box(x1, 140.0, x1 + 160.0, 560.0),
            confidence=0.92,
        )
        out = fusion.update(
            people=[p],
            faces=[],
            now_ms=1000 + idx * 100,
            thresholds=cal.identity,
            matcher=lambda _emb: None,
            face_reid_skipped=True,
        )
        assigned_ids.append(out[0].person_id)

    assert len(set(assigned_ids)) == 1, f"Expected velocity tracker to keep single track ID, got {assigned_ids}"


def test_video_replay_backtest_end_to_end_landscape_and_portrait(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    video_720p = tmp_path / "desk_720p.mp4"
    reg_face = tmp_path / "zhangsan.jpg"
    asr_jsonl = tmp_path / "asr_events.jsonl"
    out_dir = tmp_path / "replay_out"

    # Generate synthetic 1280x720 RGB video (12 frames @ 15 FPS)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(video_720p), fourcc, 15.0, (1280, 720))
    assert vw.isOpened()
    for i in range(12):
        img = np.full((720, 1280, 3), 40 + i * 5, dtype=np.uint8)
        cv2.circle(img, (420 + i * 6, 300), 60, (120, 180, 230), -1)
        vw.write(img)
    vw.release()

    # Registration face crop & timed ASR script
    cv2.imwrite(str(reg_face), np.full((128, 128, 3), 140, dtype=np.uint8))
    asr_jsonl.write_text(
        json.dumps({"t_s": 0.25, "text": "我手里拿的是什么", "doa_deg": -15.0}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Create a temporary offline mono config (fake DetPose/FaceReID/VLM + disabled stereo)
    base_srv = json.loads((root / "config" / "server.json").read_text(encoding="utf-8"))
    base_srv["gpu_pool"]["stereo_depth"]["backend"] = "disabled"
    base_srv["semantic_vlm"]["provider"] = "fake"  # server.json would fall back to a public cloud VLM
    offline_mono_cfg = tmp_path / "server.offline_mono.json"
    offline_mono_cfg.write_text(json.dumps(base_srv, ensure_ascii=False, indent=2), encoding="utf-8")

    rep = asyncio.run(
        run_video_replay(
            video_720p,
            server_config_path=offline_mono_cfg,
            calibration_path=root / "config" / "calibration.json",
            robots_path=root / "config" / "robots.example.json",
            sample_fps=15.0,
            register_specs=[f"张三={reg_face}"],
            asr_script_path=asr_jsonl,
            output_dir=out_dir,
            annotate=True,
            sync_semantic=True,
        )
    )

    assert rep["video"]["processed_width"] == 1280
    assert rep["video"]["processed_height"] == 720
    assert rep["video"]["frames_processed"] == 12
    assert rep["performance"]["stereo_backend"] == "disabled"
    assert rep["perception_summary"]["avg_people_per_frame"] >= 1.0
    assert rep["perception_summary"]["depth_source_counts"].get("mono_prior", 0) > 0
    assert rep["perception_summary"]["mono_distance_m"] is not None
    assert rep["vlm_summary"]["calls"] >= 2  # initial scene_change + scripted ASR
    assert any(item["trigger"] == "asr" for item in rep["timeline"])

    json_path = Path(rep["report_json"])
    md_path = Path(rep["report_md"])
    assert json_path.exists() and json_path.stat().st_size > 200
    assert md_path.exists() and "单目 RGB 真实视频回测报告" in md_path.read_text(encoding="utf-8")
    if rep["annotated_video"]:
        ann_path = Path(rep["annotated_video"])
        assert ann_path.exists() and ann_path.stat().st_size > 1000

    # Also verify vertical 720x1280 portrait video adapts cleanly without crashing
    video_portrait = tmp_path / "phone_portrait.mp4"
    vwp = cv2.VideoWriter(str(video_portrait), fourcc, 15.0, (720, 1280))
    assert vwp.isOpened()
    for i in range(4):
        vwp.write(np.full((1280, 720, 3), 80 + i * 10, dtype=np.uint8))
    vwp.release()

    rep_p = asyncio.run(
        run_video_replay(
            video_portrait,
            server_config_path=offline_mono_cfg,
            calibration_path=root / "config" / "calibration.json",
            robots_path=root / "config" / "robots.example.json",
            sample_fps=15.0,
            output_dir=tmp_path / "replay_portrait",
            annotate=False,
            sync_semantic=True,
        )
    )
    assert (rep_p["video"]["processed_width"], rep_p["video"]["processed_height"]) == (720, 1280)
    assert rep_p["video"]["frames_processed"] == 4
    assert rep_p["perception_summary"]["depth_source_counts"].get("mono_prior", 0) > 0
