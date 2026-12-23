"""Tests for UnifiedSemanticService, trigger policy, Decider, Set-of-Mark binding, and degradation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from vision_v3.attention.engine import MultiPersonAttentionEngine
from vision_v3.config import (
    GalleryConfig,
    HostCalibrationConfig,
    RobotProfile,
    SemanticTriggerThresholds,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
)
from vision_v3.contracts.messages import AsrEvent
from vision_v3.core.types import Box, HeadPose, LipActivity, Person3D, StereoFrame, Vec3, WorldSnapshot
from vision_v3.inference.backends import DetPoseRawOutput, FakeDetPoseBackend, RawPersonDetPose
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.semantic.decider import HybridSocialDecider, addressed_to_robot, deictic_target
from vision_v3.semantic.marks import Mark, _draw_marks_pil, bind_names, choose_marks
from vision_v3.semantic.service import SYSTEM_PROMPT_V3, UnifiedSemanticService
from vision_v3.semantic.trigger import SemanticTriggerPolicy
from vision_v3.semantic.vlm_client import FakeVlmClient, VlmResponse
from vision_v3.session.manager import SessionManager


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


def _snapshot_at(ts_ms: int, *person_ids: str) -> WorldSnapshot:
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    people = [Person3D(pid, None, Box(0, 0, 32, 48), 0.9) for pid in person_ids]
    return WorldSnapshot("robot_a", StereoFrame("robot_a", ts_ms, ts_ms, ts_ms, img), people=people)


def _make_manager(tmp_path: Path, vlm: FakeVlmClient, det: FakeDetPoseBackend | None = None) -> SessionManager:
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    pool = SharedGpuInferencePool(srv.gpu_pool, det_pose_backend=det)
    return SessionManager(srv, gpu_pool=pool, semantic_service=UnifiedSemanticService(srv.semantic_vlm, client=vlm))


def test_full_sentence_is_analyzed_even_after_a_partial_pre_trigger() -> None:
    policy = SemanticTriggerPolicy()
    stream = [
        ("你看", False, True),  # first visual partial: pre-trigger once
        ("你看我手里", False, False),  # further partials of the same utterance are ignored
        ("你看我手里这个杯子好看吗", True, True),  # the full question must never be dropped
        ("你看我手里这个杯子好看吗", True, False),  # re-sent final
        ("你看我手里这个", False, False),  # late partial after the final
    ]
    for i, (text, is_final, expected) in enumerate(stream):
        asr = AsrEvent(robot_id="robot_a", utterance_id="u1", text=text, is_final=is_final, ts_ms=5000 + i * 200)
        decision = policy.evaluate_asr(asr, now_ms=asr.ts_ms, thresholds=SemanticTriggerThresholds())
        assert decision.should_run is expected, (text, is_final, decision.reason)

    follow_up = AsrEvent(robot_id="robot_a", utterance_id="u2", text="那这个呢", is_final=False, ts_ms=9000)
    assert policy.evaluate_asr(follow_up, now_ms=9000, thresholds=SemanticTriggerThresholds()).should_run is True


def test_slow_partial_answer_never_arrives_after_the_full_sentence(tmp_path: Path) -> None:
    class _EchoVlm(FakeVlmClient):
        """Answers with the utterance it was asked about; the partial is the slower of the two."""

        async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None) -> VlmResponse:
            said = next((ln[6:] for ln in user_prompt.splitlines() if ln.startswith("用户刚才说：")), "")
            await asyncio.sleep(0.12 if said == "你看" else 0.01)
            return VlmResponse(text="", structured={"semantic_answer": said}, model="m", provider="fake", latency_ms=1.0)

    mgr = _make_manager(tmp_path, _EchoVlm())
    broadcast: list[str] = []

    async def run() -> None:
        sess = mgr.get_or_create("robot_a")
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        await sess.process_frame(StereoFrame("robot_a", 1, 5000, 5005, img))
        sess.add_feedback_listener(lambda _snap, fb, _source: broadcast.append(fb.semantic_answer))

        def say(text: str, is_final: bool):
            return sess.handle_asr(
                AsrEvent(robot_id="robot_a", utterance_id="u1", text=text, is_final=is_final, ts_ms=5010)
            )

        partial = asyncio.create_task(say("你看", False))
        await asyncio.sleep(0.03)
        final = await say("你看我手里这个杯子好看吗", True)
        assert final is not None and final.semantic_answer == "你看我手里这个杯子好看吗"
        assert await partial is None

    try:
        asyncio.run(run())
        assert broadcast == ["你看我手里这个杯子好看吗"]
    finally:
        mgr.close()


def test_ongoing_state_wakes_vlm_once_despite_detector_flicker() -> None:
    policy = SemanticTriggerPolicy()
    thresholds = SemanticTriggerThresholds()

    def run_for(start_ms: int, seconds: int, event: str | None) -> list[str]:
        fired = []
        for i in range(seconds * 15):
            ts = start_ms + i * 67
            visible = event is not None and i % 5 != 4  # the detector loses the object every 5th frame
            decision = policy.evaluate_frame(
                _snapshot_at(ts, "person_1"), [event] if visible else [], thresholds=thresholds
            )
            if decision.should_run:
                fired.append(str(decision.trigger))
        return fired

    # Holding a cup for a minute: one call for the event, then only the 6 s presence heartbeat
    first_minute = run_for(100_000, 60, "object_presented:person_1:cup")
    assert first_minute.count("scene_change") == 1
    assert 8 <= first_minute.count("heartbeat") <= 10

    # Put down for longer than event_rearm_ms, then picked up again: that is a new event
    assert "scene_change" not in run_for(161_000, 5, None)
    assert run_for(166_500, 5, "object_presented:person_1:cup").count("scene_change") == 1


def test_event_raised_during_debounce_or_inflight_call_is_not_lost() -> None:
    thresholds = SemanticTriggerThresholds(min_event_interval_ms=1200, heartbeat_interval_ms=60_000)

    def new_policy() -> SemanticTriggerPolicy:
        policy = SemanticTriggerPolicy()
        assert policy.evaluate_frame(
            _snapshot_at(10_000, "person_1"), ["person_entered:person_1"], thresholds=thresholds
        ).should_run
        return policy

    # person_entered is reported on a single frame, here inside the debounce window
    policy = new_policy()
    both = ("person_1", "person_2")
    assert not policy.evaluate_frame(
        _snapshot_at(10_300, *both), ["person_entered:person_2"], thresholds=thresholds
    ).should_run
    late = policy.evaluate_frame(_snapshot_at(11_300, *both), [], thresholds=thresholds)
    assert late.should_run and late.events == ("person_entered:person_2",)
    assert not policy.evaluate_frame(_snapshot_at(12_600, *both), [], thresholds=thresholds).should_run

    # ... and here while the previous call is still running
    policy = new_policy()
    held = policy.evaluate_frame(
        _snapshot_at(12_000, *both), ["person_entered:person_2"], thresholds=thresholds, busy=True
    )
    assert not held.should_run and held.reason == "semantic_inflight"
    assert policy.evaluate_frame(_snapshot_at(12_067, *both), [], thresholds=thresholds).events == (
        "person_entered:person_2",
    )

    # Somebody who already left again is not worth a call
    policy = new_policy()
    policy.evaluate_frame(_snapshot_at(10_300, *both), ["person_entered:person_2"], thresholds=thresholds)
    assert not policy.evaluate_frame(_snapshot_at(11_300, "person_1"), [], thresholds=thresholds).should_run


def test_deferred_newcomer_event_reaches_vlm_prompt_and_feedback(tmp_path: Path) -> None:
    two_people = {"on": False}

    def scene(_img: np.ndarray) -> DetPoseRawOutput:
        boxes = [Box(20, 20, 140, 230)] + ([Box(180, 20, 300, 230)] if two_people["on"] else [])
        return DetPoseRawOutput(people=[RawPersonDetPose(b, 0.9, track_id=i + 1) for i, b in enumerate(boxes)])

    vlm = FakeVlmClient()
    mgr = _make_manager(tmp_path, vlm, FakeDetPoseBackend(scene_provider=scene))

    async def run() -> None:
        sess = mgr.get_or_create("robot_a")
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        assert (await sess.process_frame(StereoFrame("robot_a", 1, 5000, 5005, img))).feedback is not None
        two_people["on"] = True
        assert (await sess.process_frame(StereoFrame("robot_a", 2, 5300, 5305, img))).feedback is None
        step = await sess.process_frame(StereoFrame("robot_a", 3, 6300, 6305, img))
        assert step.feedback is not None and step.feedback.trigger == "scene_change"
        assert step.feedback.events[0] == "person_entered:person_2"
        assert "person_entered:person_2" in vlm.last_user_prompt

    try:
        asyncio.run(run())
    finally:
        mgr.close()
