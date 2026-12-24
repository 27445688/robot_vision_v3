"""Tests for RTMW temporal waving prioritization and 68-pt expression -> Qwen3-VL FP8 flow."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from vision_v3.attention.engine import MultiPersonAttentionEngine
from vision_v3.config import (
    GalleryConfig,
    HostCalibrationConfig,
    RobotProfile,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    WholeBodyThresholds,
)
from vision_v3.contracts.messages import EmbeddedTelemetry
from vision_v3.core.types import (
    Box,
    FaceObservation,
    HeadPose,
    Person3D,
    StereoFrame,
    Vec3,
    WaveActivity,
    WorldSnapshot,
)
from vision_v3.inference.backends import (
    DetPoseRawOutput,
    FakeDetPoseBackend,
    RawPersonDetPose,
    _synthetic_keypoints_for_box,
)
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.perception.wholebody_geometry import FacialCueTracker, WaveActivityTracker
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient
from vision_v3.session.manager import SessionManager


def test_wave_tracker_detects_oscillation_and_rejects_static_or_head_scratch() -> None:
    tracker = WaveActivityTracker()
    thresh = WholeBodyThresholds()
    box = Box(180, 60, 460, 460)

    # 1. Genuine waving: raised right wrist swinging left-right-left away from head
    offsets = [-45.0, 45.0, -45.0, 45.0, -40.0, 40.0]
    last_wave = None
    for dx in offsets:
        kpts = _synthetic_keypoints_for_box(box, right_wrist_raised=True, right_wrist_dx=dx)
        last_wave = tracker.update("p_wave", kpts, box, ["open_palm"], thresh)
    assert last_wave is not None and last_wave.is_waving is True
    assert last_wave.hand == "right" and last_wave.reversals >= 2

    # 2. Static raised hand (no horizontal reversals) -> NOT waving
    for _ in range(6):
        kpts_static = _synthetic_keypoints_for_box(box, right_wrist_raised=True, right_wrist_dx=0.0)
        static_res = tracker.update("p_static", kpts_static, box, [], thresh)
    assert static_res.is_waving is False

    # 3. Hand oscillating right next to ear/head (scratching head / phone) -> EXCLUDED
    for dx in [-18.0, 18.0, -18.0, 18.0, -18.0, 18.0]:
        kpts_scratch = _synthetic_keypoints_for_box(box, right_wrist_near_head=True, right_wrist_dx=dx)
        scratch_res = tracker.update("p_scratch", kpts_scratch, box, [], thresh)
    assert scratch_res.is_waving is False


def test_attention_prioritizes_specific_waver_without_interrupting_active_speaker() -> None:
    cal = HostCalibrationConfig()
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())

    def _p(pid: str, name: str, z: float, az: float, waving: bool = False) -> Person3D:
        return Person3D(
            person_id=pid,
            body_track_id=int(pid.split("_")[-1]),
            body_box=Box(100, 50, 300, 440),
            confidence=0.95,
            face=FaceObservation(Box(160, 70, 240, 160), 0.95, liveness_ok=True),
            position_3d=Vec3(0.0, 0.0, z),
            body_azimuth_deg=az,
            body_elevation_deg=0.0,
            head_pose=HeadPose(0.0, 0.0, 0.0, True, 0.95),
            wave_activity=WaveActivity(waving, "right" if waving else None, 3 if waving else 0, 0.4 if waving else 0.0, 0.9 if waving else 0.0),
            gestures=["waving"] if waving else [],
            name=name,
            identity_state="identified",
            identity_confidence=0.9,
        )

    def _snap(ts: int, people: list[Person3D], fid: int) -> WorldSnapshot:
        return WorldSnapshot("robot_a", StereoFrame("robot_a", fid, ts, ts + 5, np.zeros((480, 640, 3), dtype=np.uint8)), people=people)

    # Frame 1: Person 1 is actively speaking -> MUST NOT be interrupted mid-sentence by Person 2 waving
    engine.update_telemetry(
        EmbeddedTelemetry(robot_id="robot_a", device_ts_ms=1000, doa_deg=0.0, doa_confidence=0.9, vad_active=True)
    )
    dec_talk = engine.step(_snap(1000, [_p("person_1", "张三", 0.9, 0.0), _p("person_2", "李四", 1.3, 25.0, waving=True)], 1), calibration=cal)
    assert dec_talk.command.mode == "speaker" and dec_talk.command.target_person_id == "person_1"

    # Frame 2: Person 1 finishes speaking (now silent post-speech dwell), Person 2 waves -> immediately prioritizes Person 2!
    engine.update_telemetry(
        EmbeddedTelemetry(robot_id="robot_a", device_ts_ms=1600, doa_deg=None, vad_active=False)
    )
    dec_wave = engine.step(_snap(1600, [_p("person_1", "张三", 0.9, 0.0), _p("person_2", "李四", 1.3, 25.0, waving=True)], 2), calibration=cal)
    assert dec_wave.command.mode == "wave"
    assert dec_wave.command.target_person_id == "person_2"
    assert dec_wave.command.target_name == "李四"
    assert "person_waving:person_2" in dec_wave.events

    # Frame 3: Still within 2.5s wave greet dwell -> holds gaze on 李四 even after hand drops
    dec_hold = engine.step(_snap(2600, [_p("person_1", "张三", 0.9, 0.0), _p("person_2", "李四", 1.3, 25.0, waving=False)], 3), calibration=cal)
    assert dec_hold.command.mode == "wave" and dec_hold.command.target_person_id == "person_2"


def test_facial_cue_shift_wakes_qwen3_vl_for_per_person_emotion_feedback(tmp_path: Path) -> None:
    # 1. Unit check on 68-pt FacialCueTracker
    cue_tracker = FacialCueTracker()
    thresh = WholeBodyThresholds()
    box = Box(180, 60, 460, 460)
    for _ in range(3):
        c_neutral = cue_tracker.update("person_1", _synthetic_keypoints_for_box(box, smile_lift=0.0), thresh)
    assert c_neutral is not None and c_neutral.changed is False

    c_smile = cue_tracker.update("person_1", _synthetic_keypoints_for_box(box, smile_lift=1.0), thresh)
    assert c_smile is not None and c_smile.changed is True and c_smile.cue_hint == "smile"

    # 2. End-to-end RobotSession test: neutral frames skip VLM, sudden smile wakes VLM and populates person_emotions!
    frame_step = {"idx": 0}

    def dynamic_scene(img: np.ndarray) -> DetPoseRawOutput:
        idx = frame_step["idx"]
        frame_step["idx"] += 1
        smile = 1.0 if idx == 4 else 0.0
        b = Box(80, 40, 240, 230)
        return DetPoseRawOutput(
            people=[RawPersonDetPose(b, 0.95, _synthetic_keypoints_for_box(b, smile_lift=smile), track_id=1)]
        )

    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    pool = SharedGpuInferencePool(srv.gpu_pool, det_pose_backend=FakeDetPoseBackend(scene_provider=dynamic_scene))
    fake_vlm = FakeVlmClient()
    sem = UnifiedSemanticService(srv.semantic_vlm, client=fake_vlm)
    mgr = SessionManager(srv, gpu_pool=pool, semantic_service=sem)
    mgr.calibration_store.patch({"attention": {"send_gaze_target": True}})
    try:
        sess = mgr.get_or_create("robot_a")
        img = np.full((240, 320, 3), 120, dtype=np.uint8)
        results = []
        for i in range(5):
            # Space frames 1500ms apart after initial entry so debounce allows expression_changed trigger cleanly
            ts = 1000 + i * 1500
            res = asyncio.run(sess.process_frame(StereoFrame("robot_a", i + 1, ts, ts + 5, img, img)))
            results.append(res)

        # Frame 5 (idx=4): smile cue fires -> wakes Qwen3-VL FP8 -> person_emotions populated!
        last = results[-1]
        assert any(e.startswith("expression_changed:person_1:smile") for e in last.attention.events)
        assert last.feedback is not None
        assert last.feedback.emotion == "happy"
        assert last.feedback.person_emotions.get("person_1") == "happy"
        assert "面部线索:smile" in fake_vlm.last_user_prompt
        assert last.compat_v2["legacy_face"]["tracks"][0]["expression"] == "happy"
    finally:
        mgr.close()
