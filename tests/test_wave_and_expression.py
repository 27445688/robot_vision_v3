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
    Keypoints133,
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


FRAME_MS = 80  # some 12 frames per second


def _face(*, smile: float = 0.0, yaw: float = 0.0, eyes_closed: bool = False) -> tuple[Keypoints133, HeadPose]:
    keypoints = _synthetic_keypoints_for_box(Box(180, 60, 460, 460), yaw_deg=yaw, smile_lift=smile)
    if eyes_closed:
        lids = [23 + i for i in (37, 38, 40, 41, 43, 44, 46, 47)]
        keypoints.points[lids, 1] = keypoints.points[23 + 36, 1]
    return keypoints, HeadPose(yaw, 0.0, 0.0, True, 0.9)


def _noticed(faces: list[tuple[Keypoints133, HeadPose]]) -> list[tuple[int, str | None]]:
    """The frames on which a change of expression is reported."""
    tracker = FacialCueTracker()
    cues = [
        tracker.update("person_1", keypoints, WholeBodyThresholds(), now_ms=1000 + FRAME_MS * i, head_pose=pose)
        for i, (keypoints, pose) in enumerate(faces)
    ]
    return [(i, cue.cue_hint) for i, cue in enumerate(cues) if cue is not None and cue.changed]


def test_a_smile_is_noticed_once_and_when_it_lasts() -> None:
    calm, smiling = [_face()] * 12, [_face(smile=0.4)]
    assert _noticed(calm + smiling * 30) == [(16, "smile")]  # after a quarter of a second
    assert _noticed(calm + smiling * 2 + calm) == []
    assert _noticed(calm + smiling * 10 + calm * 4 + smiling * 10) == [(16, "smile"), (74, "smile")]
    assert _noticed([_face(smile=0.05 * (i % 2)) for i in range(60)]) == []  # the points waver
    assert _noticed([_face()] + smiling * 30) == []  # somebody who smiles from the start looks like that


def test_turning_the_head_and_blinking_are_no_change_of_expression() -> None:
    calm = [_face()] * 12
    turns = [_face(yaw=yaw) for yaw in (-6, -17, -29, -36, -50, -70, -70, -50, -36, -29, -17, -6)]
    assert _noticed(calm + turns + calm + [_face(yaw=30)] * 20 + calm) == []
    assert _noticed(calm + [_face(eyes_closed=True)] * 4 + calm) == []
    assert _noticed(calm + [_face(eyes_closed=True)] * 20) == [(25, "eyes_closed")]  # a second is no blink
    # Smiling while looking to the side counts just the same
    aside = [_face(yaw=25)]
    assert _noticed(calm + aside * 12 + [_face(yaw=25, smile=0.4)] * 10) == [(28, "smile")]


def test_the_model_is_asked_to_look_at_a_face_and_not_told_what_to_see(tmp_path: Path) -> None:
    now = {"smile": 0.0}

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        box = Box(400, 40, 800, 700)
        keypoints = _synthetic_keypoints_for_box(box, smile_lift=now["smile"])
        return DetPoseRawOutput(people=[RawPersonDetPose(box, 0.95, keypoints, track_id=1)])

    config = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    pool = SharedGpuInferencePool(config.gpu_pool, det_pose_backend=FakeDetPoseBackend(scene_provider=scene))
    vlm = FakeVlmClient()
    manager = SessionManager(
        config, gpu_pool=pool, semantic_service=UnifiedSemanticService(config.semantic_vlm, client=vlm)
    )
    try:
        session = manager.get_or_create("robot_a")
        looks = []
        for i in range(60):
            now["smile"] = 0.6 if i >= 45 else 0.0
            ts = 10_000 + FRAME_MS * i
            picture = np.zeros((720, 1280, 3), dtype=np.uint8)
            picture[:, 400:800] = 100 + i  # where the person is; tells from which frame a picture comes
            step = asyncio.run(session.process_frame(StereoFrame("robot_a", i + 1, ts, ts, picture)))
            if step.feedback is not None:
                # cut out of the full picture, so without the frame that is drawn around people
                faces = [(int(face.min()) - 100, int(face.max()) - 100) for face in vlm.last_closeups]
                looks.append((i, step.feedback, vlm.last_user_prompt, faces))
        assert len(looks) == 2
        assert looks[0][3] == [(0, 0)] and "第二张图是P1的脸部放大图" in looks[0][2]
        frame, feedback, prompt, faces = looks[1]
        assert frame == 49 and feedback.trigger == "scene_change"
        assert "请对比平时的脸回答：P1现在是不是在笑？" in prompt and "就填空字符串" in prompt and "不能为空" not in prompt
        assert "smile" not in prompt and "第二张图是P1平时的脸，第三张图是P1现在的脸" in prompt
        (usual, _), (present, _) = faces
        assert present == 49 and 13 < 45 - usual <= 26  # one to two seconds before the smile began
        assert feedback.emotion == "happy" and feedback.person_emotions == {"person_1": "happy"}
        assert feedback.people[0].expression_hint == "smile"
    finally:
        manager.close()
