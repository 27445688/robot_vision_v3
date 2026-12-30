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


def _walker(*, motion: str = "moving_left") -> Person3D:
    """Somebody who hurries past at the other end of the room."""
    person = _person("person_7", z_m=6.0)
    person.body_box, person.motion_state = Box(400, 200, 510, 415), motion
    return person


def _followed(engine: MultiPersonAttentionEngine, frames: range, *people: Person3D) -> list[str | None]:
    return [_sees(engine, frame, *people).command.target_person_id for frame in frames]


def test_whoever_hurries_past_is_followed_until_they_stop_or_are_gone() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    sitting = _person("person_1", z_m=5.4)
    assert _followed(engine, range(10), sitting) == [None] * 10
    start = [_sees(engine, frame, sitting, _walker()) for frame in range(10, 40)]
    assert [s.command.target_person_id for s in start] == [None] * 2 + ["person_7"] * 28
    assert {(s.command.mode, s.command.state) for s in start[2:]} == {("glance", "tracking")}
    assert start[-1].command.body_box is not None
    assert [e for s in start for e in s.events] == ["person_passing:person_7:moving_left"]

    assert _followed(engine, range(40, 42), sitting) == [None] * 2  # not found for a moment
    behind_a_desk = _walker()
    behind_a_desk.body_box = Box(300, 100, 370, 190)
    assert _followed(engine, range(42, 60), sitting, behind_a_desk) == ["person_7"] * 18
    head_turns = _walker(motion="unknown")
    assert _followed(engine, range(60, 90), sitting, head_turns) == ["person_7"] * 30

    stopped = _followed(engine, range(90, 110), sitting, _walker(motion="stationary"))
    assert stopped == ["person_7"] * 12 + [None] * 8  # 1.2 s

    assert _followed(engine, range(110, 120), sitting, _walker())[2:] == ["person_7"] * 8
    assert _followed(engine, range(120, 130), sitting) == [None] * 10  # gone
    other = _walker()
    other.person_id = "person_8"
    assert _followed(engine, range(130, 136), sitting, _walker())[2:] == ["person_7"] * 4
    assert _followed(engine, range(136, 142), sitting, other)[2:] == ["person_8"] * 4  # does not wait for the first


def test_the_person_in_front_is_left_only_for_a_moment() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    near = _person("person_1", z_m=1.0)
    assert _followed(engine, range(100), near) == ["person_1"] * 100
    look = _followed(engine, range(100, 300), near, _walker())
    first, brief = look.index("person_7"), 13  # 1.2 s and the frame it starts on
    assert first == 2 and look[2:15] == ["person_7"] * brief
    assert look[15:82] == ["person_1"] * 67  # not again within 8 s
    assert "person_7" in look[82:85]

    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    _followed(engine, range(5), near)
    assert _followed(engine, range(5, 9), near, _walker())[-1] == "person_7"
    assert _followed(engine, range(9, 12), near) == ["person_1"] * 3  # gone, so straight back

    # Somebody further away is not left waiting for a word, so the whole walk is watched
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    further = _person("person_1", z_m=3.0)
    assert set(_followed(engine, range(5), further)) == {"person_1"}
    assert set(_followed(engine, range(5, 65), further, _walker())[2:]) == {"person_7"}
    after = _followed(engine, range(65, 90), further)
    assert after[:12] == [None] * 12 and after[13:] == ["person_1"] * 12

    # Speaking, waving and what the brain asks for come first
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    assert _followed(engine, range(5), further, _walker())[-1] == "person_7"
    engine.mark_speaker("person_1", now_ms=10_500, hold_ms=3000)
    assert _followed(engine, range(5, 30), further, _walker()) == ["person_1"] * 25

    # Afterwards the robot stays with whom it had turned to, and does not go back to somebody from before
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    two = [_person("person_1", z_m=3.0), _person("person_2", z_m=2.8)]
    before = _followed(engine, range(5), *two)[-1]
    other = "person_1" if before == "person_2" else "person_2"
    assert _followed(engine, range(5, 9), *two, _walker())[-1] == "person_7"
    engine.mark_speaker(other, now_ms=10_900, hold_ms=1000)
    assert set(_followed(engine, range(9, 24), *two)) == {other}
    assert _followed(engine, range(24, 28), *two, _walker())[-1] == "person_7"
    second = _walker()
    second.person_id = "person_8"
    assert _followed(engine, range(28, 33), *two, second)[-1] == "person_8"
    assert _followed(engine, range(33, 50), *two)[-1] == other

    waves = _person("person_2", z_m=5.0)
    waves.gestures = ["waving"]
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    assert _followed(engine, range(5), _walker())[-1] == "person_7"
    assert _sees(engine, 5, waves, _walker()).command.mode == "wave"


def test_a_clock_that_is_set_back_does_not_stop_the_robot_from_following_people() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    assert _followed(engine, range(5000, 5010), _walker())[-1] == "person_7"
    assert _followed(engine, range(10), _person("person_1", z_m=3.0))[-1] == "person_1"


def test_one_walk_is_reported_once_even_if_the_head_turns_meanwhile() -> None:
    engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
    walk = [_walker(motion="unknown" if frame % 20 > 9 else "moving_left") for frame in range(200)]
    events = [e for frame, walker in enumerate(walk) for e in _sees(engine, frame, walker).events]
    assert events == ["person_passing:person_7:moving_left"]


def test_whoever_comes_into_view_because_the_head_turns_has_not_come_in() -> None:
    def comes_into_view(motion: str) -> list[str]:
        engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
        person = _person("person_1", z_m=3.0)
        person.motion_state = motion
        first = _sees(engine, 0, person).events
        person.motion_state = "stationary"
        rest = [e for frame in range(1, 40) for e in _sees(engine, frame, person).events]
        return first + rest

    assert comes_into_view("stationary") == ["person_entered:person_1"]
    assert comes_into_view("unknown") == []


def test_the_brain_can_have_anybody_followed_who_is_in_the_picture() -> None:
    far = [_person("person_1", z_m=5.0), _person("person_2", name="李四", z_m=6.0)]
    for wish, found in (
        ({"target_person_id": "person_1"}, "person_1"),
        ({"target_name": "李四"}, "person_2"),
        ({"target_person_id": "person_3"}, None),
    ):
        engine = MultiPersonAttentionEngine("robot_a", RobotProfile())
        assert _sees(engine, 0, *far).command.target_person_id is None
        directive = VisionDirective(robot_id="robot_a", request_id="q", action="look_at", ts_ms=10_050, **wish)
        engine.apply_directive(directive, calibration=HostCalibrationConfig())
        command = _sees(engine, 1, *far).command
        assert (command.mode, command.target_person_id) == ("directive", found)
        assert command.state == ("tracking" if found else "waiting")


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
