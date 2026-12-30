"""Tests for single-stream monocular RGB architecture (1280x720 default + arbitrary resolutions)
and the real RGB video replay & backtest engine.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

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
from vision_v3.perception.monocular import HeldObjectFilter, MonoDistanceSmoother, estimate_person_distance_mono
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


def test_somebody_far_away_measures_as_far_and_not_as_unknown_or_near() -> None:
    def measure(box: Box, *, face_px: float = 0.0, shoulders_px: float = 0.0, yaw_deg: float = 60.0) -> float | None:
        points = np.zeros((133, 3), np.float32)
        if face_px:
            points[23 + 8] = (box.x1 + 20, box.y1 + 10 + face_px, 0.8)  # chin
            points[[23 + 19, 23 + 24]] = (box.x1 + 20, box.y1 + 10, 0.8)  # eyebrows
        if shoulders_px:
            points[5] = (box.x1 + 10, box.y1 + 40, 0.8)
            points[6] = (box.x1 + 10 + shoulders_px, box.y1 + 40, 0.8)
        person = Person3D(
            person_id="p",
            body_track_id=None,
            body_box=box,
            confidence=0.8,
            keypoints=Keypoints133(points),
            head_pose=HeadPose(yaw_deg, 0.0, 0.0, False, 0.8),
        )
        return estimate_person_distance_mono(person, StereoCameraProfile(), frame_width=1280, frame_height=720)

    # As seen in an office. At the back of the room: a head behind a screen, somebody at a desk
    assert measure(Box(467, 165, 494, 196)) == 6.0
    assert measure(Box(580, 210, 624, 298), face_px=11, shoulders_px=20) == 6.0
    # Somebody at the next desk, side-on. The face says 5.6 to 6.2 m, the foreshortened shoulders 2.5 m
    side_on = [measure(Box(340, 175, 420, 291), face_px=face_px, shoulders_px=73) for face_px in (23.0, 22.0, 21.0)]
    assert all(z is not None and 4.8 <= z <= 6.0 for z in side_on) and max(side_on) - min(side_on) < 0.7
    # Somebody walking past: the face says 7.6 m, the shoulders 2.6 m
    assert measure(Box(706, 210, 821, 422), face_px=17, shoulders_px=70) >= 5.0

    # Close by, a cue that says far away is wrong: here the shoulders are seen almost edge-on
    assert measure(Box(300, 60, 700, 700), shoulders_px=25, yaw_deg=0.0) == pytest.approx(1.0, abs=0.05)
    assert measure(Box(300, 60, 700, 700), face_px=125, shoulders_px=25, yaw_deg=0.0) == pytest.approx(1.04, abs=0.05)
    assert measure(Box(500, 100, 750, 700), shoulders_px=40, yaw_deg=0.0) == pytest.approx(1.6, abs=0.1)


def test_only_what_stays_at_the_hand_counts_as_held() -> None:
    def held_on(sightings: list[int], *, frames: int = 30, fps: int = 12) -> list[int]:
        held = HeldObjectFilter()
        out = []
        for i in range(frames):
            person = Person3D(person_id="p", body_track_id=1, body_box=Box(0, 0, 100, 200), confidence=0.9)
            cup = Detection3D(label="cup", box=Box(90, 100, 110, 130), confidence=0.6)
            if i in sightings:
                person.held_objects, cup.owner_person_id = ["cup"], "p"
            held.update([person], [cup], 10_000 + round(1000 * i / fps))
            assert (cup.owner_person_id == "p") == (person.held_objects == ["cup"])
            if person.held_objects:
                out.append(i)
        return out

    assert held_on([5, 6, 25]) == []  # something orange on the desk behind the arm
    assert held_on(list(range(5, 30))) == list(range(7, 30))
    assert held_on(list(range(2, 30, 3))) == list(range(8, 30, 3))  # found on every third frame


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


def test_p0_p2_bind_names_preserves_unnamed_subjects_and_dedups() -> None:
    from vision_v3.semantic.marks import Mark, bind_names

    marks = [
        Mark(number=1, person_id="person_1", name=None, box=Box(10, 10, 100, 200), side="画面左边"),
        Mark(number=2, person_id="person_2", name=None, box=Box(200, 10, 300, 200), side="画面中间"),
    ]
    out, used = bind_names("办公室内，【1】和【2】正在办公桌前工作，【1】看了看屏幕，【9】不存在。", marks)
    assert out == "办公室内，左边的人和中间的人正在办公桌前工作，左边的人看了看屏幕，不存在。"
    assert used == set()

    out_dedup, _ = bind_names("P1【1】在看书，【2】也在看。", marks)
    assert out_dedup == "左边的人在看书，中间的人也在看。"


def test_p0_p2_hand_raised_debounce_and_person_left_grace_hysteresis() -> None:
    from vision_v3.attention.engine import MultiPersonAttentionEngine
    from vision_v3.config import HostCalibrationConfig, RobotProfile, WholeBodyThresholds
    from vision_v3.core.types import WorldSnapshot
    from vision_v3.inference.backends import _synthetic_keypoints_for_box
    from vision_v3.perception.wholebody_geometry import extract_hand_gestures
    from vision_v3.semantic.trigger import SemanticTriggerPolicy

    wthr = WholeBodyThresholds()
    # Tiny occluded desk box (<90px height) must NOT emit hand_raised
    tiny_box = Box(400, 180, 445, 250)  # height = 70 < 90
    tiny_kpts = _synthetic_keypoints_for_box(tiny_box, right_wrist_raised=True)
    g_tiny, _ = extract_hand_gestures(tiny_kpts, tiny_box, wthr)
    assert "hand_raised" not in g_tiny

    # Clear person box emits hand_raised in gesture list
    clear_box = Box(200, 80, 420, 440)  # height = 360
    clear_kpts = _synthetic_keypoints_for_box(clear_box, right_wrist_raised=True)
    # Place wrist clearly above shoulder (>12% of box height) with elbow visible
    clear_kpts.points[8] = [390.0, 220.0, 0.85]
    clear_kpts.points[10] = [395.0, float(clear_kpts.points[6, 1]) - 60.0, 0.85]
    g_clear, _ = extract_hand_gestures(clear_kpts, clear_box, wthr)
    assert "hand_raised" in g_clear

    # AttentionEngine: rising-edge confirm (3 frames) + cooldown + person_left grace TTL + far entry confirm
    cal = HostCalibrationConfig()
    eng = MultiPersonAttentionEngine("robot_a", RobotProfile())
    img = np.zeros((720, 1280, 3), dtype=np.uint8)

    def _p(pid: str, box: Box, *, gestures: list[str] | None = None) -> Person3D:
        return Person3D(
            person_id=pid,
            body_track_id=int(pid.split("_")[-1]),
            body_box=box,
            confidence=0.92,
            gestures=list(gestures or []),
        )

    # Far tiny person (height 80 / 720 = 11% < 22%): needs 3 frames to confirm entry
    far_box = Box(500, 180, 560, 260)
    d1 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 1, 1000, 1005, img), people=[_p("person_1", clear_box, gestures=["hand_raised"]), _p("person_2", far_box)]), calibration=cal)
    assert "person_entered:person_1" in d1.events
    assert "person_entered:person_2" not in d1.events
    assert "hand_raised:person_1" not in d1.events  # streak 1/3

    d2 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 2, 1100, 1105, img), people=[_p("person_1", clear_box, gestures=["hand_raised"]), _p("person_2", far_box)]), calibration=cal)
    assert "person_entered:person_2" not in d2.events  # streak 2/3
    assert "hand_raised:person_1" not in d2.events  # streak 2/3

    d3 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 3, 1200, 1205, img), people=[_p("person_1", clear_box, gestures=["hand_raised"]), _p("person_2", far_box)]), calibration=cal)
    assert "person_entered:person_2" in d3.events  # streak 3/3 confirmed!
    assert "hand_raised:person_1" in d3.events  # rising edge confirmed!

    # Frame 4: hand stays raised -> MUST NOT emit hand_raised again!
    d4 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 4, 1300, 1305, img), people=[_p("person_1", clear_box, gestures=["hand_raised"]), _p("person_2", far_box)]), calibration=cal)
    assert "hand_raised:person_1" not in d4.events

    # Brief disappearance of person_2 for 400ms (< 1000ms grace) -> NO person_left and NO re-entry storm!
    d5 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 5, 1600, 1605, img), people=[_p("person_1", clear_box)]), calibration=cal)
    assert "person_left:person_2" not in d5.events
    d6 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 6, 1700, 1705, img), people=[_p("person_1", clear_box), _p("person_2", far_box)]), calibration=cal)
    assert "person_entered:person_2" not in d6.events

    # Gone for >= 1000ms -> emits person_left cleanly once
    d7 = eng.step(WorldSnapshot("robot_a", StereoFrame("robot_a", 7, 2800, 2805, img), people=[_p("person_1", clear_box)]), calibration=cal)
    assert "person_left:person_2" in d7.events

    # A raised hand or a blink is reported as an event but never wakes the large model on its own
    pol = SemanticTriggerPolicy()
    snap = WorldSnapshot("robot_a", StereoFrame("robot_a", 10, 5000, 5005, img), people=[_p("person_1", clear_box)])
    assert pol.evaluate_frame(snap, ["person_entered:person_1"], thresholds=cal.semantic_trigger).should_run is True
    later = WorldSnapshot("robot_a", StereoFrame("robot_a", 11, 9500, 9505, img), people=[_p("person_1", clear_box)])
    for event, look in (
        ("hand_raised:person_1", False),
        ("expression_changed:person_1:eyes_closed", False),
        ("expression_changed:person_1:smile", True),
    ):
        assert pol.evaluate_frame(later, [event], thresholds=cal.semantic_trigger).should_run is look, event


def test_p0_p2_mono_profile_distance_lip_gate_and_unidentified_face_reid_throttle(tmp_path: Path) -> None:
    from vision_v3.config import (
        FaceReIDPoolConfig,
        GalleryConfig,
        GpuPoolConfig,
        HostCalibrationConfig,
        LiveCalibrationStore,
        SemanticVlmConfig,
        ServerConfig,
        ServiceConfig,
        WholeBodyThresholds,
    )
    from vision_v3.core.types import FaceObservation
    from vision_v3.inference.backends import _synthetic_keypoints_for_box
    from vision_v3.perception.wholebody_geometry import LipActivityTracker
    from vision_v3.session.manager import SessionManager

    profile = StereoCameraProfile()
    thr = MonocularThresholds()

    # 1. Profile person (yaw=55 deg): narrow face width but normal height -> vertical face height keeps distance accurate (~2.0-3.2m, not 5.5m)
    kpts_prof = _make_keypoints(cx=640.0, top_y=180.0, scale=0.45)
    # Foreshorten eyes & shoulders by 0.5x to simulate 60-deg side profile
    kpts_prof.points[23 + 36, 0] = 630.0
    kpts_prof.points[23 + 45, 0] = 650.0
    kpts_prof.points[5, 0] = 600.0
    kpts_prof.points[6, 0] = 680.0
    prof_p = Person3D(
        person_id="p_prof",
        body_track_id=None,
        body_box=Box(560, 170, 710, 440),
        confidence=0.9,
        keypoints=kpts_prof,
        face=FaceObservation(Box(622, 180, 658, 252), 0.9),  # narrow width=36, height=72 -> fy*0.18/72 = 2.4m
        head_pose=HeadPose(yaw_deg=55.0, pitch_deg=0.0, roll_deg=0.0, facing_robot=False, confidence=0.9),
    )
    z_prof = estimate_person_distance_mono(prof_p, profile, frame_width=1280, frame_height=720, thresholds=thr)
    assert z_prof is not None and 1.8 <= z_prof <= 3.0

    # 2. Occluded person with no keypoints/face still gets conservative Cue 5 body_box fallback instead of None
    occ_p = Person3D(
        person_id="p_occ",
        body_track_id=None,
        body_box=Box(500, 180, 610, 340),
        confidence=0.85,
        keypoints=None,
        face=None,
    )
    z_occ = estimate_person_distance_mono(occ_p, profile, frame_width=1280, frame_height=720, thresholds=thr)
    assert z_occ is not None and 2.5 <= z_occ <= 4.5

    # 3. LipActivityTracker suppresses tiny far mouths & extreme profile yaw
    lip = LipActivityTracker()
    wthr = WholeBodyThresholds()
    big_box = Box(180, 60, 460, 460)
    profile_pose = HeadPose(yaw_deg=60.0, pitch_deg=0.0, roll_deg=0.0, facing_robot=False, confidence=0.9)
    for step in range(6):
        opening = 0.04 if step % 2 == 0 else 0.28
        res = lip.update("p_side", _synthetic_keypoints_for_box(big_box, mouth_open_ratio=opening), wthr, head_pose=profile_pose)
    assert res is not None and res.is_speaking is False

    # 4. Unidentified FaceReID throttling skips frames inside unidentified_refresh_ms when gallery has no match
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool=GpuPoolConfig(face_reid=FaceReIDPoolConfig(identified_refresh_ms=1000, unidentified_refresh_ms=250)),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    mgr = SessionManager(srv, calibration_store=LiveCalibrationStore())
    try:
        sess = mgr.get_or_create("r_anon")
        img = np.full((240, 320, 3), 120, dtype=np.uint8)

        async def _run() -> None:
            # Frame 1 (t=1000): runs FaceReID -> unknown (empty gallery)
            await sess.process_frame(StereoFrame("r_anon", 1, 1000, 1005, img, img))
            # Frames 2..4 (t=1066, 1133, 1200): within 250ms -> SKIPPED!
            for fid, ts in ((2, 1066), (3, 1133), (4, 1200)):
                await sess.process_frame(StereoFrame("r_anon", fid, ts, ts + 5, img, img))
            # Frame 5 (t=1260): >= 250ms -> refreshes FaceReID!
            await sess.process_frame(StereoFrame("r_anon", 5, 1260, 1265, img, img))
            st = sess.state_snapshot()
            assert st["face_reid_runs"] == 2
            assert st["face_reid_skips"] == 3

        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_p0_p2_replay_exact_sample_fps_vlm_md_priority_and_async_flush(tmp_path: Path) -> None:
    from benchmarks.replay_video import _render_markdown_report

    root = Path(__file__).resolve().parents[1]
    video_15 = tmp_path / "sample_15fps.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(video_15), fourcc, 15.0, (640, 360))
    assert vw.isOpened()
    for i in range(30):  # 2.0s @ 15 FPS
        vw.write(np.full((360, 640, 3), 50 + (i % 20) * 3, dtype=np.uint8))
    vw.release()

    base_srv = json.loads((root / "config" / "server.json").read_text(encoding="utf-8"))
    base_srv["gpu_pool"]["stereo_depth"]["backend"] = "disabled"
    base_srv["semantic_vlm"]["provider"] = "fake"
    base_srv["semantic_vlm"]["async_frame_semantic"] = True
    cfg_path = tmp_path / "server.async_mono.json"
    cfg_path.write_text(json.dumps(base_srv, ensure_ascii=False, indent=2), encoding="utf-8")

    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"t_s": 1.0, "speech_s": 0.5, "text": "你看到了什么"}\n', encoding="utf-8")

    # 1. Exact --sample-fps 12 on 15 FPS video (30 frames -> 24 frames, NOT 30!) + --async-semantic trailing flush!
    rep = asyncio.run(
        run_video_replay(
            video_15,
            server_config_path=cfg_path,
            calibration_path=root / "config" / "calibration.json",
            robots_path=root / "config" / "robots.example.json",
            sample_fps=12.0,
            asr_script_path=questions,
            output_dir=tmp_path / "out_12fps",
            annotate=False,
            sync_semantic=False,  # exercises --async-semantic tuple unpack!
        )
    )
    assert rep["video"]["sample_fps"] == 12.0
    assert rep["video"]["frames_processed"] == 24
    assert rep["vlm_summary"]["urgent"] == {"raised": 0, "described": 0, "missed": [], "wait_ms": {"p50": None, "max": None}}
    assert [row["events"] for row in rep["timeline"] if row["trigger"] == "asr"] == [["asr:你看到了什么"]]

    # 2. Markdown timeline preserves ALL VLM rows even when non-VLM events exceed 120 rows
    fake_tl = [
        {
            "t_s": i * 0.1,
            "t_str": f"00:{i*0.1:04.1f}",
            "frame_id": i + 1,
            "trigger": "event",
            "events": ["gaze_change"],
            "gaze_mode": "ambient",
            "gaze_target": "person_1",
            "distance_m": 1.5,
            "semantic_answer": "",
            "scene_summary": "",
            "emotion": None,
            "person_emotions": {},
            "vlm_ms": 0.0,
        }
        for i in range(200)
    ]
    fake_tl.append(
        {
            "t_s": 25.0,
            "t_str": "00:25.0",
            "frame_id": 300,
            "trigger": "scene_change",
            "events": ["person_waving:person_1"],
            "gaze_mode": "wave",
            "gaze_target": "person_1",
            "distance_m": 1.4,
            "semantic_answer": "尾段关键VLM输出必须保留",
            "scene_summary": "左边的人坐在桌前",
            "emotion": "happy",
            "person_emotions": {"person_1": "happy"},
            "vlm_ms": 510.0,
        }
    )
    fake_tl.append({**fake_tl[-1], "trigger": "asr", "semantic_answer": "", "scene_summary": "", "error": "timeout"})
    rep["timeline"] = fake_tl
    md = _render_markdown_report(rep)
    assert "尾段关键VLM输出必须保留<br>左边的人坐在桌前" in md  # the description is what has to be judged
    assert "看图失败：timeout" in md
    assert "完整保留全部 VLM 语义行" in md
    assert "开心" in md


def test_long_descriptions_fit_into_the_annotated_picture() -> None:
    from PIL import Image, ImageDraw, ImageFont

    from benchmarks.replay_video import _wrap

    draw, font = ImageDraw.Draw(Image.new("RGB", (640, 100))), ImageFont.load_default()
    text = "".join(chr(ord("a") + i % 26) for i in range(150))
    lines = _wrap(draw, text, font, 600, 2)
    assert len(lines) == 2 and "".join(lines) == text
    assert all(draw.textlength(line, font=font) <= 600 for line in lines)
    cut = _wrap(draw, text * 3, font, 600, 2)
    assert len(cut) == 2 and cut[-1].endswith("…")
    assert _wrap(draw, "", font, 600, 2) == []


def test_passing_motion_vlm_mark_translation_and_emotion_visibility_guard() -> None:
    from vision_v3.attention.engine import MultiPersonAttentionEngine
    from vision_v3.config import HostCalibrationConfig, RobotProfile, SemanticVlmConfig
    from vision_v3.core.types import WorldSnapshot
    from vision_v3.semantic.service import EMOTION_ZH, INTENSITY_ZH, UnifiedSemanticService, emotion_to_zh
    from vision_v3.semantic.vlm_client import FakeVlmClient

    # 1. The emotions and intensities are the ones the brain knows, and have Chinese labels
    assert set(EMOTION_ZH) == {
        "happy", "surprised", "curious", "focused", "tired", "sad", "annoyed", "confused", "neutral"
    }
    assert set(INTENSITY_ZH) == {"subtle", "moderate", "strong"}
    assert emotion_to_zh("happy", "strong") == "开心·强烈" and emotion_to_zh(None) == "-"
    assert emotion_to_zh("neutral") == "平静"
    assert emotion_to_zh("happy") == "开心"
    assert emotion_to_zh("curious") == "好奇"

    # 2. Rapidly walking person triggers motion_state='moving_left' + person_passing event
    cal = HostCalibrationConfig()
    fusion = PersonFaceReIDFusion()
    eng = MultiPersonAttentionEngine("robot_a", RobotProfile())
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    passing_events: list[str] = []
    last_snap: WorldSnapshot | None = None
    last_att = None
    for idx, x1 in enumerate([900.0, 860.0, 815.0, 770.0, 725.0]):
        p_sit = Person3D(person_id="person_1", body_track_id=1, body_box=Box(300, 170, 410, 310), confidence=0.92)
        p_walk = Person3D(person_id="person_7", body_track_id=7, body_box=Box(x1, 200, x1 + 95, 420), confidence=0.92)
        people = fusion.update(
            people=[p_sit, p_walk],
            faces=[],
            now_ms=2000 + idx * 100,
            thresholds=cal.identity,
            matcher=lambda _e: (None, 0.0, 0.0),
            face_reid_skipped=True,
        )
        snap = WorldSnapshot("robot_a", StereoFrame("robot_a", idx + 1, 2000 + idx * 100, 2005 + idx * 100, img), people=people)
        att = eng.step(snap, calibration=cal)
        passing_events.extend(e for e in att.events if e.startswith("person_passing:"))
        last_snap, last_att = snap, att

    assert any(e == "person_passing:person_7:moving_left" for e in passing_events)
    assert last_snap is not None and last_att is not None

    # 3. VLM prompt translates internal 'person_7' -> 'P2' + motion text, and visibility guard clamps
    # hallucinated non-neutral emotion back to 'neutral' when nobody has a clearly visible face!
    fake_vlm = FakeVlmClient()
    svc = UnifiedSemanticService(SemanticVlmConfig(provider="fake"), client=fake_vlm)
    last_att.events = ["person_passing:person_7:moving_left"]
    fb = asyncio.run(svc.analyze(last_snap, last_att, trigger="scene_change", calibration=cal))
    assert "person_7" not in fake_vlm.last_user_prompt
    assert "P2正向左快速走过" in fake_vlm.last_user_prompt
    assert "正在向左快速走动" in fake_vlm.last_user_prompt
    assert "面部看不清" in fake_vlm.last_user_prompt
    # FakeVlmClient returns 'happy', but neither person has a clear observable face -> clamped to 'neutral'!
    assert fb.emotion == "neutral"
    assert all(v == "neutral" for v in fb.person_emotions.values())
