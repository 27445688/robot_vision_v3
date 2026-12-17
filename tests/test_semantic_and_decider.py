"""Tests for UnifiedSemanticService, Bounded Decider, Set-of-Mark privacy binding, and degradation."""

from __future__ import annotations

import asyncio

import numpy as np

from vision_v3.attention.engine import MultiPersonAttentionEngine
from vision_v3.config import HostCalibrationConfig, RobotProfile, SemanticVlmConfig
from vision_v3.contracts.messages import AsrEvent
from vision_v3.core.types import Box, HeadPose, LipActivity, Person3D, StereoFrame, Vec3, WorldSnapshot
from vision_v3.semantic.decider import HybridSocialDecider, addressed_to_robot, deictic_target
from vision_v3.semantic.marks import Mark, _draw_marks_pil, bind_names, choose_marks
from vision_v3.semantic.service import SYSTEM_PROMPT_V3, UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient


def _make_scene() -> tuple[WorldSnapshot, Person3D, Person3D]:
    p1 = Person3D(
        person_id="person_1",
        body_track_id=1,
        body_box=Box(60, 50, 260, 440),
        confidence=0.95,
        position_3d=Vec3(-0.3, 0.0, 0.9),
        body_azimuth_deg=18.0,
        head_pose=HeadPose(3.0, 0.0, 0.0, True, 0.95),
        lip_activity=LipActivity(0.18, 0.04, True, 0.9),
        held_objects=["cup"],
        name="张三",
        identity_state="identified",
        identity_confidence=0.91,
    )
    p2 = Person3D(
        person_id="person_2",
        body_track_id=2,
        body_box=Box(360, 60, 580, 440),
        confidence=0.92,
        position_3d=Vec3(0.4, 0.0, 1.5),
        body_azimuth_deg=-15.0,
        head_pose=HeadPose(55.0, 0.0, 0.0, False, 0.92),
        name="李四",
        identity_state="identified",
        identity_confidence=0.88,
    )
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    snap = WorldSnapshot("robot_a", StereoFrame("robot_a", 10, 5000, 5008, img), people=[p1, p2])
    return snap, p1, p2


def test_bounded_decider_distinguishes_robot_addressed_vs_side_talk() -> None:
    snap, p1, p2 = _make_scene()
    decider = HybridSocialDecider()

    async def run() -> None:
        a_robot = await decider.decide(
            [addressed_to_robot(), deictic_target(["person_1:cup", "book"])],
            asr=AsrEvent(robot_id="robot_a", utterance_id="u1", text="你看看我手里这个杯子好看吗", ts_ms=5000),
            snapshot=snap,
            active_speaker=p1,
        )
        assert a_robot[0].probability is not None and a_robot[0].probability > 0.85
        assert a_robot[1].choice == "person_1:cup"

        a_side = await decider.decide(
            [addressed_to_robot()],
            asr=AsrEvent(robot_id="robot_a", utterance_id="u2", text="明天中午吃啥", ts_ms=5100),
            snapshot=snap,
            active_speaker=p2,  # turned away in 2-person scene -> side talk!
        )
        assert a_side[0].probability is not None and a_side[0].probability < 0.35

    asyncio.run(run())


def test_set_of_mark_hides_names_from_vlm_and_binds_locally_with_fallback() -> None:
    snap, p1, _p2 = _make_scene()
    cal = HostCalibrationConfig()
    att = MultiPersonAttentionEngine("robot_a", RobotProfile()).step(snap, calibration=cal)
    att.active_speaker = p1

    # Verify Set-of-Mark binds 【1】 -> （张三） locally and never leaks "张三" into VLM user prompt
    fake_vlm = FakeVlmClient()
    svc = UnifiedSemanticService(SemanticVlmConfig(provider="fake", privacy_mask_names=True), client=fake_vlm)
    asr = AsrEvent(robot_id="robot_a", utterance_id="utt_42", text="你看看我手里拿着什么", ts_ms=5010)
    fb = asyncio.run(svc.analyze(snap, att, trigger="asr", calibration=cal, asr=asr))

    assert "张三" not in fake_vlm.last_user_prompt
    assert "P1" in fake_vlm.last_user_prompt
    assert "（张三）" in fb.semantic_answer
    assert fb.utterance_id == "utt_42"
    assert fb.emotion == "happy"

    # Verify graceful perception-only degradation when VLM fails
    failing_svc = UnifiedSemanticService(
        SemanticVlmConfig(provider="fake"),
        client=FakeVlmClient(should_fail=True),
    )
    fb_deg = asyncio.run(failing_svc.analyze(snap, att, trigger="asr", calibration=cal, asr=asr))
    assert "张三" in fb_deg.scene_summary
    assert fb_deg.utterance_id == "utt_42"

    # Direct unit test of choose_marks + bind_names drops unknown/repeated tags
    marks = choose_marks(snap.people, 640, 480)
    bound, used = bind_names("【1】看着杯子，【1】又笑了，【9】不存在。", marks)
    assert bound == "（张三）看着杯子，又笑了，不存在。"
    assert used == {1}

    # Bare P1/P2 tokens bind cleanly without corrupting unrelated model codes (P50/MP10) or unnamed marks
    bound_bare, used_bare = bind_names("画面中P1正在挥手，P2在微笑，P1拿着华为P50手机和MP10。", marks)
    assert bound_bare == "画面中（张三）正在挥手，（李四）在微笑，张三拿着华为P50手机和MP10。"
    assert used_bare == {1, 2}

    bound_dedup, used_dedup = bind_names("P1【1】正看着机器人。", marks)
    assert bound_dedup == "（张三）正看着机器人。"
    assert used_dedup == {1}

    unnamed_marks = [Mark(number=1, person_id="p1", name=None, box=Box(10, 10, 80, 120), side="画面左边")]
    bound_unnamed, used_unnamed = bind_names("P1在看书，【1】也在看。", unnamed_marks)
    assert bound_unnamed == "P1在看书，也在看。"
    assert used_unnamed == set()

    # Compact single-line JSON instruction is present in static system prompt
    assert "单行紧凑 JSON" in SYSTEM_PROMPT_V3


def test_draw_marks_pil_fallback_handles_bgr_and_grayscale() -> None:
    snap, _p1, _p2 = _make_scene()
    marks = choose_marks(snap.people, 640, 480)

    bgr = np.full((480, 640, 3), 120, dtype=np.uint8)
    out_bgr = _draw_marks_pil(bgr, marks)
    assert out_bgr.shape == (480, 640, 3)
    assert out_bgr.dtype == np.uint8
    assert not np.array_equal(out_bgr, bgr)

    gray = np.full((480, 640), 120, dtype=np.uint8)
    out_gray = _draw_marks_pil(gray, marks)
    assert out_gray.shape == (480, 640, 3)
    assert out_gray.dtype == np.uint8
    # Purple mark box (BGR = 255, 0, 255) should be rendered cleanly onto converted RGB canvas
    assert np.any((out_gray[:, :, 0] == 255) & (out_gray[:, :, 1] == 0) & (out_gray[:, :, 2] == 255))
