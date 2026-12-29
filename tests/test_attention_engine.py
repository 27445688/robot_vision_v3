"""Tests for Multi-Person 5-state Social Attention Engine (DOA + Lip + 3D + ASR + Hysteresis)."""

from __future__ import annotations

import numpy as np

from vision_v3.attention.engine import MultiPersonAttentionEngine
from vision_v3.config import HostCalibrationConfig, RobotProfile
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry, VisionDirective
from vision_v3.core.types import (
    Box,
    FaceObservation,
    HeadPose,
    LipActivity,
    Person3D,
    StereoFrame,
    Vec3,
    WorldSnapshot,
)


def _person(
    pid: str,
    *,
    name: str | None = None,
    z_m: float = 1.0,
    az_deg: float = 0.0,
    facing: bool = True,
    lip_speaking: bool = False,
    liveness_ok: bool = True,
) -> Person3D:
    return Person3D(
        person_id=pid,
        body_track_id=int(pid.split("_")[-1]),
        body_box=Box(100, 50, 300, 440),
        confidence=0.95,
        face=FaceObservation(Box(160, 70, 240, 160), 0.95, liveness_ok=liveness_ok),
        position_3d=Vec3(0.0, 0.0, z_m),
        body_azimuth_deg=az_deg,
        body_elevation_deg=0.0,
        head_pose=HeadPose(0.0 if facing else 55.0, 0.0, 0.0, facing, 0.95),
        lip_activity=LipActivity(0.18 if lip_speaking else 0.03, 0.04 if lip_speaking else 0.002, lip_speaking, 0.9 if lip_speaking else 0.05),
        name=name,
        identity_state="identified" if name else "unknown",
        identity_confidence=0.9 if name else None,
    )


def _snap(ts_ms: int, people: list[Person3D], frame_id: int = 1) -> WorldSnapshot:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = StereoFrame("robot_a", frame_id, ts_ms, ts_ms + 5, img)
    return WorldSnapshot("robot_a", frame, people=people)


def test_doa_plus_lip_disambiguates_close_seated_speakers_and_holds_dwell() -> None:
    cal = HostCalibrationConfig()
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile(mic_mount="base"))

    # Two people sit very close inside the same DOA cone (~12 deg and ~18 deg), but person_2 is closer & moving lips!
    p1 = _person("person_1", name="大人", z_m=1.6, az_deg=12.0, facing=True, lip_speaking=False)
    p2 = _person("person_2", name="小孩", z_m=0.8, az_deg=16.0, facing=True, lip_speaking=True)

    engine.update_telemetry(
        EmbeddedTelemetry(robot_id="robot_a", device_ts_ms=1000, doa_deg=15.0, doa_confidence=0.9, vad_active=True)
    )
    dec1 = engine.step(_snap(1000, [p1, p2], frame_id=1), calibration=cal)
    assert dec1.command.mode == "speaker"
    assert dec1.command.target_person_id == "person_2"
    assert dec1.command.target_name == "小孩"

    # Speech ends at t=1500ms: robot keeps polite post-speech eye contact for 3000ms instead of snapping away
    engine.update_telemetry(
        EmbeddedTelemetry(robot_id="robot_a", device_ts_ms=1500, doa_deg=None, vad_active=False)
    )
    p2_quiet = _person("person_2", name="小孩", z_m=0.8, az_deg=16.0, facing=True, lip_speaking=False)
    dec2 = engine.step(_snap(2200, [p1, p2_quiet], frame_id=2), calibration=cal)
    assert dec2.command.mode == "speaker"
    assert dec2.command.reason == "speaker_post_speech_dwell"
    assert dec2.command.target_person_id == "person_2"


def test_flat_screen_spoof_face_cannot_steal_gaze() -> None:
    cal = HostCalibrationConfig()
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    spoof = _person("person_1", z_m=0.5, az_deg=0.0, facing=True, liveness_ok=False)
    real_user = _person("person_2", z_m=1.2, az_deg=-15.0, facing=True, liveness_ok=True)
    dec = engine.step(_snap(1000, [spoof, real_user]), calibration=cal)
    assert dec.command.target_person_id == "person_2"


def _sees(engine: MultiPersonAttentionEngine, frame: int, *people: Person3D):
    """One frame at 10 frames per second."""
    snapshot = _snap(10_000 + 100 * frame, list(people), frame_id=frame)
    return engine.step(snapshot, calibration=HostCalibrationConfig())


def test_people_at_the_back_of_the_room_are_left_alone() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    for frame in range(100):  # so small that they are found on some frames only
        found = [_person(f"person_{i}", z_m=6.0) for i in range(1, 4) if (frame // 7 + i) % 3]
        seen = _sees(engine, frame, *found)
        assert (seen.command.target_person_id, seen.command.state, seen.events) == (None, "idle", [])


def test_somebody_at_the_limit_does_not_come_and_go() -> None:
    wavering = [3.4, 3.7, 4.0, 3.6, 3.3, 3.9, 4.1, 3.5]
    for first_m, target in ((3.4, "person_1"), (3.8, None)):  # stays on the side where they were first
        engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
        frames = [_sees(engine, frame, _person("person_1", z_m=([first_m] + wavering * 5)[frame])) for frame in range(40)]
        assert {f.command.target_person_id for f in frames} == {target}
        assert sum(len(f.events) for f in frames) == (1 if target else 0)

    # Sat there all along and suddenly measures as near: that is not somebody coming in
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    distances = [5.0] * 40 + [2.6] * 20 + [5.0] * 20 + [2.6] * 20
    events = [e for frame, z_m in enumerate(distances) for e in _sees(engine, frame, _person("person_1", z_m=z_m)).events]
    assert "person_entered:person_1" not in events


def test_whoever_comes_in_or_comes_closer_is_announced() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())

    def walk(start: int, distances: list[float]) -> list[str]:
        events = []
        for frame, z_m in enumerate(distances, start):
            person = _person("person_1", z_m=z_m)
            person.body_box = Box(300, 100, 300 + 400 / z_m, 100 + 600 / z_m)
            events += [event.split(":")[0] for event in _sees(engine, frame, person).events]
        return events

    closer = [5.5 - 0.1 * i for i in range(41)]
    assert walk(0, [5.5] * 50) == []  # at the other end of the room
    assert walk(50, closer) == ["person_entered"]
    assert walk(91, closer[::-1] + [5.5] * 30) == ["person_left"]
    assert walk(162, closer) == ["person_entered"]  # and back again

    # Near from the start: walks off to the other end of the room and comes back
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    assert walk(0, [1.5] * 50) == ["person_entered"]
    assert walk(50, closer[::-1] + [5.5] * 30) == ["person_left"]
    assert walk(121, closer) == ["person_entered"]

    # Leaves the picture and returns to the same seat
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    assert walk(0, [1.5] * 50) == ["person_entered"]
    assert [event for frame in range(50, 70) for event in _sees(engine, frame).events] == ["person_left:person_1"]
    assert walk(70, [1.5] * 5) == ["person_entered"]


def test_a_wave_and_somebody_hurrying_past_count_at_any_distance() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    near, far = _person("person_1", z_m=1.0), _person("person_2", z_m=5.5)
    assert _sees(engine, 0, near, far).command.target_person_id == "person_1"
    far.gestures = ["waving"]
    waved = _sees(engine, 1, near, far)
    assert (waved.command.target_person_id, waved.command.mode, waved.events) == ("person_2", "wave", ["person_waving:person_2"])
    far.gestures = []
    assert _sees(engine, 10, near, far).command.target_person_id == "person_2"
    assert _sees(engine, 40, near, far).command.target_person_id == "person_1"

    far.motion_state = "moving_left"
    events = [e for frame in range(41, 60) for e in _sees(engine, frame, near, far).events]
    assert events == ["person_passing:person_2:moving_left"]
    far.held_objects, far.gestures = ["cup"], ["hand_raised"]  # what somebody over there holds is of no interest
    assert [e for frame in range(60, 80) for e in _sees(engine, frame, near, far).events] == []


def test_everybody_in_the_frame_is_described_and_not_only_the_target() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    guest = _person("person_1", name="小明", z_m=0.8, lip_speaking=True)
    guest.held_objects = ["cup"]
    photo = _person("person_2", z_m=1.5, facing=False, liveness_ok=False)
    photo.body_box, photo.gestures = Box(420, 100, 600, 460), ["waving"]
    people = engine.step(_snap(1000, [guest, photo]), calibration=HostCalibrationConfig()).command.people
    assert [(p.name, p.label, p.identity_state, p.distance_m) for p in people] == [
        ("小明", "小明", "identified", 0.8),
        (None, "右边的人", "unknown", 1.5),
    ]
    assert [(p.facing_robot, p.lip_speaking, p.is_waving, p.held_objects, p.liveness_ok) for p in people] == [
        (True, True, False, ["cup"], True),
        (False, False, True, [], False),
    ]


def test_newcomer_polite_glance_and_ambient_hysteresis_and_directive_override() -> None:
    cal = HostCalibrationConfig()
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())

    p1 = _person("person_1", name="张三", z_m=1.1, az_deg=0.0, facing=True)
    dec0 = engine.step(_snap(1000, [p1], frame_id=1), calibration=cal)
    assert dec0.command.mode == "ambient" and dec0.command.target_person_id == "person_1"

    # Newcomer enters near-field at t=10000ms -> brief polite glance (1200ms)
    p2 = _person("person_2", name="李四", z_m=0.9, az_deg=25.0, facing=True)
    dec_glance = engine.step(_snap(10000, [p1, p2], frame_id=2), calibration=cal)
    assert dec_glance.command.mode == "glance"
    assert dec_glance.command.target_person_id == "person_2"

    # After glance finishes (t=11500ms) and newcomer didn't speak -> returns smoothly to person_1 (hysteresis holds)
    dec_ret = engine.step(_snap(11500, [p1, p2], frame_id=3), calibration=cal)
    assert dec_ret.command.mode == "ambient"
    assert dec_ret.command.target_person_id == "person_1"

    # Explicit directive look_at("李四") overrides immediately
    engine.apply_directive(
        VisionDirective(robot_id="robot_a", request_id="req_1", action="look_at", target_name="李四", ttl_ms=5000, ts_ms=12000),
        calibration=cal,
    )
    dec_dir = engine.step(_snap(12100, [p1, p2], frame_id=4), calibration=cal)
    assert dec_dir.command.mode == "directive"
    assert dec_dir.command.target_person_id == "person_2"
    assert dec_dir.command.request_id == "req_1"

    # Voiceprint ASR boost can also confirm speaker
    engine.apply_directive(
        VisionDirective(robot_id="robot_a", request_id="req_2", action="release_gaze", ts_ms=13000),
        calibration=cal,
    )
    engine.update_asr(AsrEvent(robot_id="robot_a", utterance_id="u1", text="你好", ts_ms=13100, speaker_name="张三"))
    dec_asr = engine.step(_snap(13200, [p1, p2], frame_id=5), calibration=cal)
    assert dec_asr.command.mode == "speaker" and dec_asr.command.target_person_id == "person_1"
