"""Tests for UnifiedSemanticService, trigger policy, Decider, Set-of-Mark binding, and degradation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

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
from vision_v3.semantic.service import SYSTEM_PROMPT_V3, UnifiedSemanticService, _how_far, face_closeup
from vision_v3.semantic.trigger import SemanticTriggerPolicy
from vision_v3.semantic.vlm_client import FakeVlmClient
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

    # Six metres is the most a single camera reports, and means at least that
    people = []
    for i, (z_m, source) in enumerate(((1.25, "mono_prior"), (6.0, "mono_prior"), (1.25, "stereo"), (None, "none"))):
        person = Person3D(person_id=f"person_{i}", body_track_id=i, body_box=None, confidence=0.9, depth_source=source)
        person.position_3d = Vec3(0.0, 0.0, z_m) if z_m is not None else None
        people.append(person)
    assert [_how_far(person, digits=2) for person in people] == ["约1.25米", "6米以外", "1.25米", ""]

    # A bare 人 is left without meaning when its number goes; "有人" and "坐着的人" are not
    crowd = [
        Mark(1, "person_1", None, Box(0, 0, 100, 200), "画面左边"),
        Mark(2, "person_4", None, Box(500, 0, 560, 90), "画面中间", place="中间第一个人"),
        Mark(3, "person_2", None, Box(620, 0, 680, 90), "画面中间", place="中间第二个人"),
        Mark(4, "person_9", "小明", Box(900, 0, 1000, 300), "画面右边"),
    ]
    for said, read in {
        "工位处可见人【2】和人【3】坐在电脑前。": "工位处可见中间第一个人和中间第二个人坐在电脑前。",
        "人【1】正低头，看着人【3】。": "左边的人正低头，看着中间第二个人。",
        "有人【2】在说话，坐着的人【3】在听。": "有人在说话，坐着的人在听。",
        "左边的人【1】正在和人【4】交谈。": "左边的人正在和人（小明）交谈。",
    }.items():
        assert bind_names(said, crowd)[0] == read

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

    # Someone nobody knows is referred to by place; "P1" means nothing to whoever reads the text
    unnamed_marks = [Mark(number=1, person_id="p1", name=None, box=Box(10, 10, 80, 120), side="画面左边")]
    bound_unnamed, used_unnamed = bind_names("P1在看书，【1】也在看。", unnamed_marks)
    assert bound_unnamed == "左边的人在看书，也在看。"
    assert used_unnamed == set()
    # ... unless the model has described them already
    assert bind_names("左边穿黑衣服的人【1】在看书。", unnamed_marks)[0] == "左边穿黑衣服的人在看书。"
    assert bind_names("左边穿黑衣服的人【1】在看书。", marks)[0] == "左边穿黑衣服的人（张三）在看书。"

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


@pytest.mark.parametrize(
    ("written", "read"),
    [
        # Described already, whatever the noun
        ("穿蓝衣的姑娘【1】在看书", "穿蓝衣的姑娘在看书"),
        ("戴眼镜的小伙【1】和穿花裙子的阿姨【2】", "戴眼镜的小伙和穿花裙子的阿姨"),
        ("左侧人物【1】在看书，她【1】很专注", "左侧人物在看书，她很专注"),
        ("穿黑衣服的男子P1在看书", "穿黑衣服的男子在看书"),
        ("画面里有两个人【1】【2】。", "画面里有两个人。"),
        ("画面里有两个人【1】和【2】，都在看书", "画面里有两个人，都在看书"),
        # Half described
        ("穿黑衣的【1】在看书", "穿黑衣的人在看书"),
        ("左边【1】在看书", "左边的人在看书"),
        ("画面左侧的P1手里拿着杯子", "画面左侧的人手里拿着杯子"),
        # Not described: the tag is all there is
        ("【1】和【2】在聊天", "左边的人和右边的人在聊天"),
        ("右边穿米色开衫的人【2】看着【1】微笑", "右边穿米色开衫的人看着左边的人微笑"),
        ("右边的人【2】看着左边的人【1】，【1】在挥手", "右边的人看着左边的人，左边的人在挥手"),
        ("【1】在看书，【1】也在笑", "左边的人在看书，也在笑"),
        # A noun no list contains still leaves a readable sentence
        ("戴墨镜的歌星【1】在看书", "戴墨镜的歌星（左边的人）在看书"),
        ("【7】不存在", "不存在"),
    ],
)
def test_people_nobody_knows_are_referred_to_in_plain_words(written: str, read: str) -> None:
    box = Box(0, 0, 9, 9)
    marks = [Mark(1, "p1", None, box, "画面左边"), Mark(2, "p2", None, box, "画面右边")]
    assert bind_names(written, marks) == (read, set())


def test_known_people_are_named_once_and_never_get_lost() -> None:
    box = Box(0, 0, 9, 9)
    marks = [Mark(1, "p1", "张三", box, "画面左边"), Mark(2, "p2", None, box, "画面右边")]
    text = "左边穿灰毛衣的人【1】在挥手，右边穿米色开衫的人【2】看着【1】微笑"
    assert bind_names(text, marks) == ("左边穿灰毛衣的人（张三）在挥手，右边穿米色开衫的人看着张三微笑", {1})
    assert bind_names("画面里有两个人【1】【2】。", marks) == ("画面里有两个人（张三、右边的人）。", {1})


def _snapshot_at(ts_ms: int, *person_ids: str) -> WorldSnapshot:
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    people = [Person3D(pid, None, Box(0, 0, 32, 48), 0.9) for pid in person_ids]
    return WorldSnapshot("robot_a", StereoFrame("robot_a", ts_ms, ts_ms, ts_ms, img), people=people)


def _make_manager(tmp_path: Path, vlm: FakeVlmClient, det: FakeDetPoseBackend | None = None) -> SessionManager:
    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    pool = SharedGpuInferencePool(srv.gpu_pool, det_pose_backend=det)
    return SessionManager(srv, gpu_pool=pool, semantic_service=UnifiedSemanticService(srv.semantic_vlm, client=vlm))


def test_every_finished_sentence_is_looked_at_exactly_once() -> None:
    policy = SemanticTriggerPolicy()
    stream = [
        ("u1", "你看", False, False),  # interim text never wakes the model
        ("u1", "你看我手里这个", False, False),
        ("u1", "你看我手里这个杯子好看吗", True, True),
        ("u1", "你看我手里这个杯子好看吗", True, False),  # sent twice
        ("u2", "我头发乱不乱", True, True),  # needs the camera although no keyword says so
        ("u3", "嗯", True, False),
        ("u1", "你看我手里这个杯子好看吗", True, False),  # sent again later
    ]
    for utterance_id, text, is_final, expected in stream:
        asr = AsrEvent(robot_id="robot_a", utterance_id=utterance_id, text=text, is_final=is_final)
        decision = policy.evaluate_asr(asr, thresholds=SemanticTriggerThresholds())
        assert decision.should_run is expected, (text, is_final, decision.reason)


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

    # Holding a cup for a minute: one look for the event, then only the slow refresh
    first_minute = run_for(100_000, 60, "object_presented:person_1:cup")
    assert first_minute.count("scene_change") == 1
    assert first_minute.count("heartbeat") == 4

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
    assert not held.should_run and held.reason == "busy"
    assert policy.evaluate_frame(_snapshot_at(12_067, *both), [], thresholds=thresholds).events == (
        "person_entered:person_2",
    )

    # Somebody who already left again is not worth a call
    policy = new_policy()
    policy.evaluate_frame(_snapshot_at(10_300, *both), ["person_entered:person_2"], thresholds=thresholds)
    assert not policy.evaluate_frame(_snapshot_at(11_300, "person_1"), [], thresholds=thresholds).should_run


def test_an_expression_is_looked_at_on_the_frame_that_shows_it() -> None:
    thresholds = HostCalibrationConfig().semantic_trigger
    person = Person3D(person_id="person_1", body_track_id=1, body_box=Box(100, 100, 300, 400), confidence=0.9)

    def frame(ts_ms: int) -> WorldSnapshot:
        picture = np.zeros((480, 640, 3), dtype=np.uint8)
        return WorldSnapshot("r", StereoFrame("r", ts_ms, ts_ms, ts_ms, picture), people=[person])

    for free_at_ms, seen_at_ms in ((13_100, 11_000), (19_000, 19_000)):  # after five seconds it is no longer news
        policy = SemanticTriggerPolicy()
        assert policy.evaluate_frame(frame(10_000), [], thresholds=thresholds).trigger == "heartbeat"
        smile = "expression_changed:person_1:smile"
        assert not policy.evaluate_frame(frame(11_000), [smile], thresholds=thresholds).should_run
        assert not policy.evaluate_frame(frame(11_100), [], thresholds=thresholds).should_run
        look = policy.evaluate_frame(frame(free_at_ms), [], thresholds=thresholds)
        assert look.events == (smile,) and look.view is not None
        assert look.view.frame.device_ts_ms == seen_at_ms


def test_what_only_seems_to_be_so_is_not_told_as_a_fact() -> None:
    client = FakeVlmClient()
    service = UnifiedSemanticService(SemanticVlmConfig(provider="fake"), client=client)
    person = Person3D(person_id="person_1", body_track_id=1, body_box=Box(100, 100, 300, 400), confidence=0.9)
    person.held_objects = ["cup"]
    picture = np.zeros((480, 640, 3), dtype=np.uint8)
    snapshot = WorldSnapshot("r", StereoFrame("r", 1, 10_000, 10_000, picture), people=[person])

    def prompt_for(*events: str) -> str:
        attention = MultiPersonAttentionEngine("r", RobotProfile()).step(snapshot, calibration=HostCalibrationConfig())
        attention.events = list(events)
        asyncio.run(
            service.analyze(snapshot, attention, trigger="scene_change", calibration=HostCalibrationConfig())
        )
        return client.last_user_prompt

    held = prompt_for("object_presented:person_1:cup")
    assert "请仔细看图回答：P1手里是不是拿着东西？" in held and "cup" not in held
    assert "不是或看不清楚，就填空字符串" in held and "刚刚发生" not in held

    # What moves is measured, and one picture cannot show it
    both = prompt_for("person_entered:person_1", "expression_changed:person_1:smile", "object_presented:person_1:cup")
    assert "刚刚发生的画面变化事件：P1刚进入画面\n" in both
    assert "P1现在是不是在笑？P1手里是不是拿着东西？" in both and "不能为空" in both
    assert "是不是皱眉或挑眉？" in prompt_for("expression_changed:person_1:brow_shift")


def test_the_model_gets_the_face_that_changed_and_not_the_one_the_robot_looks_at() -> None:
    client = FakeVlmClient()
    service = UnifiedSemanticService(SemanticVlmConfig(provider="fake"), client=client)
    picture = np.zeros((480, 640, 3), dtype=np.uint8)
    people = []
    for i, x in enumerate((100, 400), 1):
        person = Person3D(person_id=f"person_{i}", body_track_id=i, body_box=Box(x, 100, x + 150, 400), confidence=0.9)
        person.face_box, person.head_pose = Box(x + 20, 120, x + 110, 210), HeadPose(0.0, 0.0, 0.0, True, 0.9)
        person.position_3d = Vec3(0.0, 0.0, 1.0)
        picture[:, x : x + 150] = 50 * i
        people.append(person)
    people[1].usual_face = np.full((90, 90, 3), 7, dtype=np.uint8)
    snapshot = WorldSnapshot("r", StereoFrame("r", 1, 10_000, 10_000, picture), people=people)
    attention = MultiPersonAttentionEngine("r", RobotProfile()).step(snapshot, calibration=HostCalibrationConfig())
    attention.command.target_person_id = "person_1"

    def faces(*events: str, **fields) -> tuple[list[int], str]:
        attention.events = list(events)
        trigger = "asr" if fields else "scene_change"
        look = service.analyze(snapshot, attention, trigger=trigger, calibration=HostCalibrationConfig(), **fields)
        asyncio.run(look)
        return [int(np.median(face)) for face in client.last_closeups], client.last_user_prompt

    shown, prompt = faces("expression_changed:person_2:smile")
    assert shown == [7, 100] and "第二张图是P2平时的脸，第三张图是P2现在的脸" in prompt and "P2现在是不是在笑？" in prompt
    assert faces("person_waving:person_1")[0] == [50]
    assert faces("expression_changed:person_1:eyes_closed")[1].count("semantic_answer 的要求：没有人提问，也没有新变化") == 1
    # Somebody has said something, so it is about them
    said = AsrEvent(robot_id="r", utterance_id="u", text="你看我", ts_ms=10_000)
    shown, prompt = faces("expression_changed:person_2:smile", asr=said)
    assert shown == [50] and "第二张图是P1的脸部放大图" in prompt and "是不是在笑" not in prompt


def test_the_face_is_cut_out_of_the_full_picture() -> None:
    picture = np.zeros((720, 1280, 3), dtype=np.uint8)
    picture[200:300, 600:690] = 255
    person = Person3D(person_id="person_1", body_track_id=1, body_box=Box(500, 180, 800, 720), confidence=0.9)
    person.face_box = Box(600, 200, 690, 300)
    person.head_pose = HeadPose(10.0, 0.0, 0.0, True, 0.9)
    closeup = face_closeup(picture, person)
    assert closeup is not None and closeup.shape[:2] == (150, 134)
    assert (closeup > 0).all(axis=2).sum() == 100 * 90  # all of it, with some room for the hair and the chin
    person.face_box = Box(-10, -10, 60, 60)  # at the edge of the picture
    assert face_closeup(picture, person).shape[:2] == (70, 78)
    person.head_pose = HeadPose(70.0, 0.0, 0.0, False, 0.9)
    assert face_closeup(picture, person) is None  # turned away
    assert face_closeup(picture, None) is None


def test_urgent_events_keep_their_distance_and_expire() -> None:
    thresholds = SemanticTriggerThresholds()
    policy = SemanticTriggerPolicy()

    def at(ts_ms: int, *events: str, **state: bool):
        return policy.evaluate_frame(_snapshot_at(ts_ms, "person_1", "person_2"), list(events), thresholds=thresholds, **state)

    assert at(10_000, "person_waving:person_1").should_run
    assert not at(10_400, "person_waving:person_2").should_run  # one second between urgent looks
    second = at(11_000)
    assert second.events == ("person_waving:person_2",) and second.view.frame.device_ts_ms == 10_400

    # The next one has to wait for a running urgent look, but not for an ordinary one
    assert not at(12_500, "person_passing:person_1:moving_left", busy=True, interruptible=True).should_run
    assert at(12_600).should_run
    assert at(20_000, "person_entered:person_1").should_run
    assert at(20_100, "person_waving:person_1", busy=True, interruptible=True).events == (
        "person_waving:person_1",
        "person_entered:person_1",
    )

    # What a question's frame shows is covered by its answer; what it interrupted and does not show is made up for
    at(30_000, "person_waving:person_2", busy=True)
    policy.question_asked()
    policy.shown_to_model(["person_waving:person_2"], 30_100)
    assert not at(31_500, "person_waving:person_2").should_run
    assert at(40_000, "person_passing:person_2:moving_left").should_run
    policy.question_asked()
    assert not at(40_300, busy=True).should_run
    assert at(41_100).events == ("person_passing:person_2:moving_left",)

    at(50_000, "person_passing:person_1:moving_right", busy=True)
    assert not at(55_100).events  # five seconds later it is no longer news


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
        step = await sess.process_frame(StereoFrame("robot_a", 3, 8100, 8105, img))
        assert step.feedback is not None and step.feedback.trigger == "scene_change"
        assert step.feedback.events[0] == "person_entered:person_2"
        assert "P2刚进入画面" in vlm.last_user_prompt

    try:
        asyncio.run(run())
    finally:
        mgr.close()
