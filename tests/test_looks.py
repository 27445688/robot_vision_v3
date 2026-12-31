"""When V3 looks, at which frame, and what it says when it cannot answer."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from vision_v3.config import (
    GalleryConfig,
    GpuPoolConfig,
    HostCalibrationConfig,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry, VisionDirective
from vision_v3.core.types import Box, StereoFrame
from vision_v3.inference.backends import (
    DetPoseRawOutput,
    FakeDetPoseBackend,
    RawObjectDet,
    RawPersonDetPose,
    _synthetic_keypoints_for_box,
)
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.semantic.annoyance import AnnoyanceCheck
from vision_v3.semantic.service import EMOTION_ZH, INTENSITY_ZH, SYSTEM_PROMPT_V3, UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient, VlmResponse
from vision_v3.session.manager import SessionManager

BODY = Box(400, 100, 880, 700)
CUP = (slice(60, 200), slice(60, 200))  # a green patch in the picture stands for "a cup is held up"


def _image(cup: bool = False) -> np.ndarray:
    image = np.full((720, 1280, 3), 110, np.uint8)
    if cup:
        image[CUP] = (0, 255, 0)
    return image


def _has_cup(image: np.ndarray) -> bool:
    return bool(image[130, 130, 1] > 200 and image[130, 130, 2] < 60)


def _one_person(image: np.ndarray) -> DetPoseRawOutput:
    keypoints = _synthetic_keypoints_for_box(BODY)
    x, y = float(keypoints.points[10, 0]), float(keypoints.points[10, 1])
    cup = [RawObjectDet("cup", Box(x - 20, y - 30, x + 20, y + 10), 0.9)] if _has_cup(image) else []
    return DetPoseRawOutput(people=[RawPersonDetPose(BODY, 0.93, keypoints)], objects=cup)


class _Vlm(FakeVlmClient):
    """Records every look; ``takes`` maps what the user said (or "background") to a duration."""

    def __init__(self, **takes: float) -> None:
        super().__init__()
        self.takes = takes
        self.looks: list[tuple[str, bool]] = []
        self.prompts: list[str] = []
        self.running = self.peak = 0
        self.hold_answers: asyncio.Event | None = None  # when set, questions are answered only after this

    async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None, closeups_bgr=()) -> VlmResponse:
        said = next((ln[6:] for ln in user_prompt.splitlines() if ln.startswith("用户刚才说：")), "background")
        self.looks.append((said, _has_cup(image_bgr)))
        self.prompts.append(user_prompt)
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            await asyncio.sleep(self.takes.get(said, 0.0))
            if said != "background" and self.hold_answers is not None:
                await self.hold_answers.wait()
        finally:
            self.running -= 1
        answer = {"semantic_answer": f"答:{said}", "scene_summary": "【1】坐在桌前", "emotion": "neutral"}
        return VlmResponse(text="", structured=answer, model="m", provider="fake", latency_ms=1.0)


class _Robot:
    """One session on a clock the test controls."""

    def __init__(self, tmp_path: Path, vlm: FakeVlmClient, scene: Callable[..., Any] = _one_person, **vlm_config: Any):
        config = ServerConfig(
            service=ServiceConfig(clock_log_path=None),
            gpu_pool=GpuPoolConfig(stereo_depth=StereoDepthPoolConfig(backend="disabled")),
            semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=True, **vlm_config),
            gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
        )
        self.manager = SessionManager(
            config,
            gpu_pool=SharedGpuInferencePool(config.gpu_pool, det_pose_backend=FakeDetPoseBackend(scene_provider=scene)),
            semantic_service=UnifiedSemanticService(config.semantic_vlm, client=vlm),
        )
        self.session = self.manager.get_or_create("r")
        self.now_ms = 10_000_000
        self.session.clock_ms = lambda: self.now_ms
        self.heard: list[Any] = []
        self.session.add_feedback_listener(lambda _snapshot, feedback, _source: self.heard.append(feedback))
        self._frame_id = 0

    async def frames(self, seconds: float, *, fps: float = 10, cup: bool = False, head_moving: bool = False):
        """Show the camera picture for a while."""
        step = None
        for _ in range(max(1, round(seconds * fps))):
            self.now_ms += round(1000 / fps)
            self._frame_id += 1
            step = await self.session.process_frame(
                StereoFrame("r", self._frame_id, self.now_ms, self.now_ms, _image(cup), head_moving=head_moving)
            )
        return step

    async def say(self, text: str, utterance_id: str | None = None, **timing: int):
        return await self.session.handle_asr(
            AsrEvent(robot_id="r", utterance_id=utterance_id or text, text=text, **timing)
        )

    async def ask(self, question: str, **fields: Any) -> dict[str, Any]:
        return await self.session.handle_directive(
            VisionDirective(robot_id="r", request_id=question, action="ask_vision", question=question, **fields)
        )


@pytest.fixture
def robot(tmp_path: Path):
    robots: list[_Robot] = []

    def make(vlm: FakeVlmClient, **kwargs: Any) -> _Robot:
        robots.append(_Robot(tmp_path / str(len(robots)), vlm, **kwargs))
        return robots[-1]

    yield make
    for item in robots:
        item.manager.close()


def test_question_is_answered_with_a_frame_from_while_it_was_asked(robot) -> None:
    for timing in ({"speech_started_ago_ms": 2700, "speech_ended_ago_ms": 700}, {}):
        vlm = _Vlm()
        r = robot(vlm)

        async def run() -> None:
            await r.frames(4.0)
            await r.frames(2.0, cup=True)  # held up while asking ...
            await r.frames(0.7)  # ... and back on the table before the text arrives
            feedback = await r.say("你看我手里这个杯子好看吗", **timing)
            assert vlm.looks[-1] == ("你看我手里这个杯子好看吗", True), timing
            assert "cup" in feedback.people[0].held_objects
            assert r.now_ms - 2800 <= feedback.device_ts_ms <= r.now_ms - 700

        asyncio.run(run())

    async def type_text() -> None:  # nobody was speaking, so it is about what can be seen now
        await r.frames(2.5)
        assert (await r.say("现在桌上有什么")).device_ts_ms >= r.now_ms - 2000
        assert vlm.looks[-1] == ("现在桌上有什么", False)

    asyncio.run(type_text())


def test_small_talk_is_looked_at_too_and_interim_text_never(robot) -> None:
    vlm = _Vlm()
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0)
        vlm.looks.clear()
        for text in ("你看", "你看我手里", "你看我手里这个"):
            interim = AsrEvent(robot_id="r", utterance_id="u1", text=text, is_final=False)
            assert await r.session.handle_asr(interim) is None
        assert vlm.looks == []
        assert (await r.say("今天上班好累啊", "u1")).semantic_answer == "答:今天上班好累啊"
        assert await r.say("今天上班好累啊", "u1") is None  # sent twice
        assert len(vlm.looks) == 1

        # However much is being said, the description of the scene does not grow old
        for i in range(32):
            await r.frames(1.0, fps=1)
            await r.session.handle_asr(AsrEvent(robot_id="r", utterance_id="u2", text=f"我跟你说{i}", is_final=False))
            await asyncio.sleep(0)
        assert [said for said, _cup in vlm.looks[1:]] == ["background", "background"]

    asyncio.run(run())


def test_newest_question_wins_and_knows_what_was_asked_before(robot) -> None:
    vlm = _Vlm(你看这个好看吗=0.2, 那这个呢=0.02)
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0)
        await asyncio.sleep(0.01)
        r.heard.clear()
        first = asyncio.create_task(r.say("你看这个好看吗"))
        await asyncio.sleep(0.03)
        r.now_ms += 1500
        second = await r.say("那这个呢")
        assert await first is None and second.semantic_answer == "答:那这个呢"
        assert [f.semantic_answer for f in r.heard] == ["答:那这个呢"]
        assert vlm.peak == 1
        assert "用户说“你看这个好看吗”" in vlm.prompts[-1]

        r.now_ms += 5000
        await r.frames(0.1)
        await r.say("第三句话")
        assert "用户说“那这个呢”，当时的回答是“答:那这个呢”" in vlm.prompts[-1]
        # Asked again after the head has turned: what was seen before the turn must not suggest an answer
        await r.say("看看左边有什么")
        await r.ask("看看左边有什么")
        assert "用户说“第三句话”" in vlm.prompts[-1] and "答:看看左边有什么" not in vlm.prompts[-1]

        r.now_ms += 40_000
        await r.frames(0.1)
        await r.say("很久以后")
        assert "上一句" not in vlm.prompts[-1]

    asyncio.run(run())


def test_a_sentence_sent_before_it_was_complete_is_no_sentence_of_its_own(robot) -> None:
    vlm = _Vlm()
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0)
        await r.say("桌上有什么")
        r.now_ms += 6000
        await r.frames(0.1)
        await r.say("你看我手里拿")
        r.now_ms += 1200
        await r.say("你看，我手里拿的什么？")
        assert "用户说“桌上有什么”" in vlm.prompts[-1] and "你看我手里拿”" not in vlm.prompts[-1]
        # Said again later it is a new sentence, and so is another one that comes quickly
        r.now_ms += 1000
        await r.say("那这个呢")
        assert "用户说“你看，我手里拿的什么？”" in vlm.prompts[-1]
        r.now_ms += 4000
        await r.frames(0.1)
        await r.say("那这个呢，好看吗")
        assert "用户说“那这个呢”" in vlm.prompts[-1]

    asyncio.run(run())


@pytest.mark.parametrize("filler", ["嗯。", "……", "？！", " 。 "])
def test_a_filler_does_not_take_the_place_of_a_question(robot, filler: str) -> None:
    vlm = _Vlm(**{"这是什么": 0.2})
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0)
        await asyncio.sleep(0.02)
        question = asyncio.create_task(r.say("这是什么"))
        await asyncio.sleep(0.05)
        assert await r.say(filler) is None
        answer = await question
        assert answer is not None and answer.semantic_answer == "答:这是什么"
        assert [said for said, _cup in vlm.looks if said != "background"] == ["这是什么"]

    asyncio.run(run())


def test_a_request_without_a_question_is_not_what_was_said_before(robot) -> None:
    vlm = _Vlm()
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0)
        await r.say("桌上有什么")
        for later_ms in (1200, 8000):  # soon after it, and when it is no beginning of a sentence any more
            r.now_ms += 1000
            await r.frames(0.1)
            just_look = VisionDirective(robot_id="r", request_id=f"look_{later_ms}", action="ask_vision")
            assert (await r.session.handle_directive(just_look))["ok"]
            r.now_ms += later_ms
            await r.frames(0.1)
            await r.ask("那这个呢")
            assert "用户说“桌上有什么”" in vlm.prompts[-1] and "用户说“”" not in vlm.prompts[-1]

    asyncio.run(run())


def test_question_takes_over_from_a_background_look(robot) -> None:
    vlm = _Vlm(background=0.3)
    r = robot(vlm)

    async def run() -> None:
        await r.frames(0.1)  # somebody is there: a background look starts
        await asyncio.sleep(0.02)
        assert vlm.looks == [("background", False)]
        answer = await asyncio.wait_for(r.say("你看到了什么"), 0.15)
        assert answer.semantic_answer == "答:你看到了什么"
        await asyncio.sleep(0.35)
        assert vlm.peak == 1 and [f.trigger for f in r.heard] == ["asr"]

    asyncio.run(run())


class _Corridor:
    """Somebody sits at the table and may wave; others may hurry past behind them."""

    SEAT = Box(150, 100, 510, 700)

    def __init__(self) -> None:
        self.waving = False
        self.walker: tuple[int, float] | None = None  # track id, distance still to go
        self._frame = 0

    def __call__(self, _image: np.ndarray) -> DetPoseRawOutput:
        self._frame += 1
        swing = 60 * math.sin(self._frame * 1.3) if self.waving else 0.0
        seated = _synthetic_keypoints_for_box(self.SEAT, right_wrist_raised=self.waving, right_wrist_dx=swing)
        people = [RawPersonDetPose(self.SEAT, 0.95, seated, track_id=1)]
        if self.walker is not None:
            track_id, left = self.walker
            box = Box(left, 150, left + 180, 650)
            people.append(RawPersonDetPose(box, 0.9, _synthetic_keypoints_for_box(box), track_id=track_id))
            self.walker = (track_id, left - 70) if left > 70 else None
        return DetPoseRawOutput(people=people)

    async def until_event(self, robot: _Robot, kind: str) -> int:
        """Show frames until this event is raised; returns the number of that frame."""
        for _ in range(20):
            if any(event.startswith(kind) for event in (await robot.frames(0.1)).attention.events):
                await asyncio.sleep(0.02)
                return robot._frame_id
        raise AssertionError(f"{kind} was never raised")


def test_waving_and_hurrying_past_are_looked_at_on_the_frame_that_shows_them(robot) -> None:
    corridor = _Corridor()
    r = robot(_Vlm(), scene=corridor)

    async def run() -> None:
        await r.frames(0.3)  # a look has just been taken, so anything ordinary would have to wait
        corridor.walker = (7, 1000.0)
        frame_id = await corridor.until_event(r, "person_passing")
        assert (r.heard[-1].frame_id, r.heard[-1].trigger) == (frame_id, "scene_change")
        assert r.heard[-1].events[0] == "person_passing:person_7:moving_left"

        await r.frames(1.0)
        corridor.waving = True
        frame_id = await corridor.until_event(r, "person_waving")
        assert (r.heard[-1].frame_id, r.heard[-1].events[0]) == (frame_id, "person_waving:person_1")
        looks = len(r.heard)
        await r.frames(2.0)  # still waving: that is one wave, not twenty
        await asyncio.sleep(0.02)
        assert len(r.heard) == looks

    asyncio.run(run())


def test_somebody_who_hurried_past_during_a_question_is_described_afterwards(robot) -> None:
    corridor = _Corridor()
    vlm = _Vlm()
    r = robot(vlm, scene=corridor)

    async def run() -> None:
        vlm.hold_answers = asyncio.Event()
        await r.frames(4.0)
        asking = asyncio.create_task(r.say("桌上有什么"))
        await asyncio.sleep(0)
        corridor.walker = (7, 1000.0)
        frame_id = await corridor.until_event(r, "person_passing")
        while corridor.walker is not None:
            await r.frames(0.1)
        await r.frames(0.1)
        vlm.hold_answers.set()
        assert (await asking).semantic_answer == "答:桌上有什么"  # the question was not interrupted
        assert "person_7" not in {p.person_id for p in r.session.frame_ring.latest().people}
        await r.frames(0.1)
        await asyncio.sleep(0.02)
        assert r.heard[-1].frame_id == frame_id and r.heard[-1].events[0].startswith("person_passing:person_7")
        assert "person_7" in {p.person_id for p in r.heard[-1].people}
        assert vlm.peak == 1

    asyncio.run(run())


def test_a_wave_takes_over_from_a_background_look_and_answers_for_it(robot) -> None:
    corridor = _Corridor()
    vlm = _Vlm(background=0.5)
    r = robot(vlm, scene=corridor)

    async def run() -> None:
        corridor.waving = True
        await corridor.until_event(r, "person_waving")  # while the look at who has come is still running
        await asyncio.sleep(0.6)
        assert [feedback.events for feedback in r.heard] == [["person_waving:person_1", "person_entered:person_1"]]
        assert len(vlm.looks) == 2 and vlm.peak == 1

    asyncio.run(run())


def test_completed_urgent_look_is_not_replayed_when_question_follows(robot) -> None:
    corridor = _Corridor()
    vlm = _Vlm()
    r = robot(vlm, scene=corridor)

    async def run() -> None:
        await r.frames(2.0)  # earlier frames without person_7
        corridor.walker = (7, 1000.0)
        frame_id = await corridor.until_event(r, "person_passing")
        assert (r.heard[-1].frame_id, r.heard[-1].events[0]) == (frame_id, "person_passing:person_7:moving_left")

        # Ask immediately after the urgent look finished, before another frame arrives, about an
        # earlier moment so the question's chosen view does not show person_7 (no shown_to_model match)
        answer = await r.say("桌上有什么", speech_started_ago_ms=1800, speech_ended_ago_ms=900)
        assert answer.semantic_answer == "答:桌上有什么"
        assert "person_7" not in {p.person_id for p in answer.people}
        corridor.walker = None
        await r.frames(1.5)  # a repeated look would come after urgent_event_interval_ms
        await asyncio.sleep(0.02)
        passing_looks = [
            fb
            for fb in r.heard
            if fb.trigger == "scene_change" and fb.events and fb.events[0].startswith("person_passing:person_7")
        ]
        assert len(passing_looks) == 1

    asyncio.run(run())


def test_background_looks_of_all_robots_leave_room_for_questions(robot) -> None:
    vlm = _Vlm(background=0.2)
    r = robot(vlm, max_concurrency=4)

    async def run() -> None:
        sessions = [r.manager.get_or_create(f"robot_{i}") for i in range(5)]
        for i, session in enumerate(sessions):
            await session.process_frame(StereoFrame(f"robot_{i}", 1, 5000, 5000, _image()))
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        assert vlm.running == 2  # two of four slots stay free for people who are waiting for an answer

    asyncio.run(run())


def test_a_look_that_failed_says_so_instead_of_answering(robot) -> None:
    class _Broken(FakeVlmClient):
        outcome: Any = None

        async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None, closeups_bgr=()) -> VlmResponse:
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return VlmResponse(text=self.outcome, structured=None, model="m", provider="fake", latency_ms=1.0)

    vlm = _Broken()
    r = robot(vlm)
    cut_off = '{"semantic_answer":"杯子是蓝色的","scene_sum'

    async def run() -> None:
        assert (await r.say("还没有画面")).error == "no_frame"
        await r.frames(1.0)
        for outcome, error in ((TimeoutError(), "timeout"), (ConnectionError(), "model_error"), (cut_off, "bad_output")):
            vlm.outcome = outcome
            feedback = await r.say(f"你看到了什么 {error}")
            assert (feedback.status, feedback.error, feedback.semantic_answer) == ("failed", error, "")
            assert feedback.scene_summary.startswith("画面中有1人：中间的人约") and "person_" not in feedback.scene_summary
            assert r.heard[-1] is feedback  # whoever waits for the answer is told, too
            result = await r.ask(f"桌上有什么 {error}")
            assert result["ok"] is False and result["error"] == error

        r.now_ms += 5000  # the camera has been silent for five seconds
        assert (await r.say("你现在看到了什么")).error == "no_frame"

    asyncio.run(run())


def test_the_model_is_told_what_this_look_is_for(robot) -> None:
    """One plain instruction per look: with all cases spelled out as conditions, the real model mixed them up."""
    vlm = _Vlm()
    r = robot(vlm)

    def instruction() -> str:
        lines = [line for line in vlm.prompts[-1].splitlines() if line.startswith("semantic_answer 的要求：")]
        assert len(lines) == 1
        return lines[0]

    async def run() -> None:
        await r.frames(0.1)
        await asyncio.sleep(0.02)
        assert "P1刚进入画面" in vlm.prompts[-1] and "刚发生的变化，不能为空" in instruction()
        await r.say("今天上班好累啊")
        assert "要看画面才能答" in instruction() and "闲聊、玩笑、倾诉，一律填空字符串" in instruction()
        assert "不是机器人本人" in instruction()  # “你是真人假人啊？” is not for the camera to answer
        await r.ask("左边有什么")
        assert "回答大脑的提问，不能为空" in instruction()
        await r.frames(20.0, fps=4, cup=True)  # the cup has long been held up when the refresh comes round
        await asyncio.sleep(0.02)
        assert r.heard[-1].trigger == "heartbeat" and "object_presented:person_1:cup" in r.heard[-1].events
        assert "没有新变化，填空字符串" in instruction() and "刚刚发生" not in vlm.prompts[-1]

    asyncio.run(run())
    assert "“semantic_answer 的要求”" in SYSTEM_PROMPT_V3


def test_something_that_is_at_the_hand_for_a_moment_only_is_not_held(robot) -> None:
    vlm = _Vlm()
    r = robot(vlm)

    async def run() -> list[str]:
        await r.frames(5.0)
        for _ in range(6):  # a thing on the desk behind the arm, found on two frames now and then
            await r.frames(0.2, cup=True)
            step = await r.frames(1.0)
            assert step.snapshot.people[0].held_objects == []
        await asyncio.sleep(0.02)
        return [event for feedback in r.heard for event in feedback.events]

    assert not any(event.startswith("object_presented") for event in asyncio.run(run()))


def test_ask_vision_after_a_head_turn_waits_for_a_new_still_frame(robot) -> None:
    vlm = _Vlm()
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0, cup=True)
        pending = asyncio.create_task(r.ask("左边有什么", fresh_frame=True))
        await asyncio.sleep(0.02)
        await r.frames(0.2, cup=True)  # still on their way from the camera when the request was made
        await r.frames(0.2, cup=True, head_moving=True)
        assert not pending.done()
        await r.frames(0.1)
        result = await pending
        assert result["ok"] is True and vlm.looks[-1] == ("background", False)  # not the old picture with the cup
        assert result["feedback"]["frame_id"] == r._frame_id

        # Without fresh_frame the latest still frame will do, not the blurred one from the turn itself
        await r.frames(0.2, head_moving=True)
        assert (await r.ask("看到什么"))["feedback"]["frame_id"] == r._frame_id - 2

        # Whoever speaks while V3 still waits for that frame has asked the newer question
        turning = asyncio.create_task(r.ask("右边有什么", fresh_frame=True))
        await asyncio.sleep(0.02)
        assert (await r.say("算了你看我")).semantic_answer == "答:算了你看我"
        await r.frames(0.5)
        assert (await turning)["error"] == "superseded"

    asyncio.run(run())


def test_what_an_answer_has_shown_is_not_looked_at_again(robot, monkeypatch: pytest.MonkeyPatch) -> None:
    async def turn_and_ask(r: _Robot, away_ms: int) -> None:
        await r.frames(5.0)
        await asyncio.sleep(0.02)
        r.heard.clear()
        r.now_ms += away_ms  # no picture in the meantime
        asked = asyncio.create_task(r.ask("这是什么", fresh_frame=True))
        while not asked.done():
            await asyncio.sleep(0)
            await r.frames(0.1, cup=True)
        await r.frames(6.0, cup=True)
        await asyncio.sleep(0.02)
        assert [feedback.trigger for feedback in r.heard] == ["directive"], away_ms

    for away_ms in (0, 3500):
        asyncio.run(turn_and_ask(robot(_Vlm()), away_ms))

    async def long_sentence(r: _Robot) -> None:
        await r.frames(5.0)
        await asyncio.sleep(0.02)
        r.heard.clear()
        monkeypatch.setattr(UnifiedSemanticService, "background_full", True)  # other robots use it
        await r.frames(1.5, cup=True)
        await r.frames(5.0, cup=True, head_moving=True)  # so the best picture is one from the start
        answer = await r.say("你看我手里这个杯子好不好看", speech_started_ago_ms=6400, speech_ended_ago_ms=900)
        assert answer.device_ts_ms <= r.now_ms - 5000
        monkeypatch.undo()
        await r.frames(6.0, cup=True)
        await asyncio.sleep(0.02)
        assert [feedback.trigger for feedback in r.heard] == ["asr"]

    asyncio.run(long_sentence(robot(_Vlm())))


def test_after_an_answer_the_background_waits_even_if_the_camera_has_only_just_started(robot) -> None:
    async def run() -> None:
        r = robot(_Vlm())
        asked = asyncio.create_task(r.ask("这是什么", fresh_frame=True))
        while not asked.done():
            await asyncio.sleep(0)
            await r.frames(0.1)
        answered_ms = r.now_ms
        while len(r.heard) < 2:  # somebody has come in, which the answer was not about
            await r.frames(0.1)
            await asyncio.sleep(0)
        assert r.heard[1].events == ["person_entered:person_1"]
        assert r.now_ms - answered_ms >= 2900

    asyncio.run(run())


def test_clocks_of_brain_and_robot_need_not_match(robot) -> None:
    vlm = _Vlm()
    r = robot(vlm)

    async def run() -> None:
        await r.frames(1.0)
        person_id = r.session.frame_ring.latest().people[0].person_id
        for skewed_ms in (0, r.now_ms - 3_600_000, r.now_ms + 3_600_000):
            result = await r.session.handle_directive(
                VisionDirective(robot_id="r", request_id="q", action="look_at", target_person_id=person_id, ts_ms=skewed_ms)
            )
            assert result["gaze_target"]["mode"] == "directive"
            assert (await r.frames(0.1)).gaze_command.mode == "directive"
        assert (await r.frames(9.0, fps=1)).gaze_command.mode != "directive"  # expired 8 s after it arrived

        await r.session.handle_asr(AsrEvent(robot_id="r", utterance_id="x", text="你好呀", ts_ms=r.now_ms + 3_600_000))
        vlm.looks.clear()
        for _ in range(35):
            await r.frames(1.0, fps=1)
            await asyncio.sleep(0)
        assert len(vlm.looks) == 2  # the 15 s refresh goes on

    asyncio.run(run())


def test_directive_does_not_swallow_somebody_entering(robot) -> None:
    distant = RawPersonDetPose(Box(540, 300, 740, 455), 0.9, _synthetic_keypoints_for_box(Box(540, 300, 740, 455)))
    visible = {"frames": 0}

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        visible["frames"] += 1
        return DetPoseRawOutput(people=[distant] if visible["frames"] > 1 else [])

    r = robot(_Vlm(), scene=scene)

    async def run() -> None:
        seen = []
        for i in range(8):
            seen += [e for e in (await r.frames(0.1)).attention.events if e.startswith("person_entered")]
            if i == 2:  # seen twice so far; somebody that small counts as entered after three frames
                await r.session.handle_directive(
                    VisionDirective(robot_id="r", request_id="q", action="look_at", target_name="x")
                )
        assert len(seen) == 1

    asyncio.run(run())


def test_whoever_asked_is_named_as_speaker_and_followed(robot) -> None:
    left, right = Box(80, 100, 480, 700), Box(800, 100, 1200, 700)
    talking = {"on": False, "n": 0}

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        talking["n"] += 1
        mouth = 0.30 if talking["on"] and talking["n"] % 2 else 0.04
        return DetPoseRawOutput(
            people=[
                RawPersonDetPose(left, 0.95, _synthetic_keypoints_for_box(left)),
                RawPersonDetPose(right, 0.93, _synthetic_keypoints_for_box(right, mouth_open_ratio=mouth)),
            ]
        )

    vlm = _Vlm()
    r = robot(vlm, scene=scene)

    async def run() -> None:
        step = await r.frames(2.0)
        assert step.gaze_command.body_box.x1 == 80
        talking["on"] = True
        await r.frames(2.0)
        talking["on"] = False
        await r.frames(0.7)
        feedback = await r.say("我今天穿得怎么样", speech_started_ago_ms=2700, speech_ended_ago_ms=700)
        assert feedback.active_speaker.label == "右边的人" and "当前锁定的说话人：P2" in vlm.prompts[-1]
        assert (await r.frames(0.1)).gaze_command.body_box.x1 == 800

    asyncio.run(run())


def test_every_frame_tells_where_the_followed_person_and_their_face_are(robot) -> None:
    offset = {"px": 0}

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        offset["px"] += 8
        body = BODY.translated(offset["px"], 0)
        return DetPoseRawOutput(people=[RawPersonDetPose(body, 0.93, _synthetic_keypoints_for_box(body))])

    r = robot(_Vlm(), scene=scene)

    async def run() -> None:
        relative = set()
        for _ in range(20):  # nobody knows this person, so face recognition only runs on some of the frames
            command = (await r.frames(0.1)).gaze_command.model_dump()
            person = command["people"][0]
            assert command["target_person_id"] == person["person_id"]
            assert (command["face_box"], command["body_box"]) == (person["face_box"], person["body_box"])
            body, face = command["body_box"], command["face_box"]
            assert body == {"x1": 400 + offset["px"], "y1": 100, "x2": 880 + offset["px"], "y2": 700}
            relative.add((face["x1"] - body["x1"], face["y1"] - body["y1"], face["x2"] - body["x1"], face["y2"] - body["y1"]))
        assert r.session.state_snapshot()["face_reid_skips"] >= 10
        assert len(relative) == 1  # the face moves with the person and never jumps
        assert (command["frame_width"], command["frame_height"]) == (1280, 720)
        assert not [key for key in command if "yaw" in key or "pitch" in key]  # turning the head is the robot's job

    asyncio.run(run())


def test_emotion_is_that_of_the_conversation_partner_and_never_guessed(robot) -> None:
    left, right = Box(80, 100, 480, 700), Box(800, 100, 1200, 700)
    facing = {"right": True}

    class _Emotional(FakeVlmClient):
        async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None, closeups_bgr=()) -> VlmResponse:
            moods = {"P1": "sad strong", "P2": "happy subtle"}
            answer = {"semantic_answer": "", "emotion": "sad", "person_emotions": moods}
            return VlmResponse(text="", structured=answer, model="m", provider="fake", latency_ms=1.0)

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        return DetPoseRawOutput(
            people=[
                RawPersonDetPose(left, 0.93, _synthetic_keypoints_for_box(left, yaw_deg=60.0)),
                RawPersonDetPose(right, 0.95, _synthetic_keypoints_for_box(right, yaw_deg=0.0 if facing["right"] else 70.0)),
            ]
        )

    r = robot(_Emotional(), scene=scene)

    async def run() -> None:
        followed = (await r.frames(1.0)).gaze_command
        assert followed.body_box.x1 == 800
        feedback = await r.say("你看我今天心情怎么样")
        assert (feedback.emotion, feedback.emotion_intensity) == ("happy", "subtle")
        assert set(feedback.person_emotions.values()) == {"neutral", "happy"}
        facing["right"] = False
        await r.frames(4.0)
        feedback = await r.say("现在呢")
        assert (feedback.emotion, feedback.emotion_intensity) == ("neutral", None)

    asyncio.run(run())


@pytest.fixture
def mood(robot):
    """``await mood(written, yaw_deg)``: what is reported when the model writes this about a person for 5 s."""
    now = {"written": "neutral", "yaw_deg": 0.0}

    class _Moody(FakeVlmClient):
        async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None, closeups_bgr=()) -> VlmResponse:
            answer = {"semantic_answer": "", "person_emotions": {"P1": now["written"]}}
            return VlmResponse(text="", structured=answer, model="m", provider="fake", latency_ms=1.0)

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        keypoints = _synthetic_keypoints_for_box(BODY, yaw_deg=now["yaw_deg"])
        return DetPoseRawOutput(people=[RawPersonDetPose(BODY, 0.93, keypoints)])

    r = robot(_Moody(), scene=scene)

    async def reported(written: str, yaw_deg: float = 0.0, *, seconds: float = 5.0) -> tuple[str, str | None]:
        now.update(written=written, yaw_deg=yaw_deg)
        await r.frames(seconds, fps=4)
        feedback = await r.say(f"第{len(r.heard)}句")
        assert list(feedback.person_emotions.values()) == [feedback.emotion]
        return feedback.emotion, feedback.emotion_intensity

    return reported


def test_being_busy_shows_in_what_somebody_does_the_rest_only_in_the_face(mood) -> None:
    async def run() -> None:
        assert await mood("focused strong", 60.0) == ("focused", "strong")
        assert await mood("happy strong", 60.0) == ("neutral", None)
        assert await mood("focused strong") == ("neutral", None)  # looks at the robot, so not busy elsewhere
        assert await mood("curious") == ("curious", "moderate")
        assert await mood("neutral strong") == ("neutral", None)
        assert await mood("angry strong") == ("neutral", None)  # not one of the known words

    asyncio.run(run())
    assert all(word in SYSTEM_PROMPT_V3 for word in (*EMOTION_ZH, *INTENSITY_ZH))


def test_annoyance_counts_only_when_two_looks_in_a_row_see_it(mood) -> None:
    async def run() -> None:
        assert await mood("annoyed strong", seconds=0.5) == ("neutral", None)
        assert await mood("annoyed strong", seconds=0.5) == ("neutral", None)  # still the same moment
        assert await mood("annoyed strong") == ("annoyed", "strong")
        assert await mood("annoyed subtle") == ("annoyed", "subtle")
        for something_else in ("happy", "neutral", "focused"):
            assert (await mood(something_else))[0] != "annoyed"
            assert await mood("annoyed", seconds=0.5) == ("neutral", None), something_else
            assert await mood("annoyed", 60.0) == ("neutral", None)  # a hidden face proves nothing ...
            assert await mood("annoyed") == ("annoyed", "moderate")  # ... either way

    asyncio.run(run())


def test_annoyance_is_confirmed_for_each_person_and_not_with_an_old_look() -> None:
    seen = AnnoyanceCheck().may_report
    assert not seen("a", "annoyed", 10_000)
    assert not seen("b", "annoyed", 11_500)
    assert seen("a", "annoyed", 12_000) and not seen("b", "annoyed", 12_000)
    assert seen("a", "annoyed", 50_000)
    assert not seen("a", "annoyed", 100_000)
    assert seen("a", "annoyed", 97_000)  # questions are answered with a picture from a little earlier


def test_sound_direction_counts_as_fresh_whatever_the_robots_clock_says(robot) -> None:
    r = robot(_Vlm())

    async def run() -> None:
        await r.frames(1.0)
        for skewed_ms in (1, 10**13):
            r.session.update_telemetry(
                EmbeddedTelemetry(robot_id="r", device_ts_ms=skewed_ms, vad_active=True, doa_deg=0.0, doa_confidence=0.9)
            )
            assert (await r.frames(0.1)).gaze_command.reason == "active_speaker_doa_lip_locked"
            assert (await r.frames(6.0, fps=1)).gaze_command.mode == "ambient"  # the last report has grown old

    asyncio.run(run())


def test_calibration_files_of_earlier_versions_still_load() -> None:
    calibration = HostCalibrationConfig.model_validate(
        {"semantic_trigger": {"visual_trigger_keywords": ["看"], "hand_raised_vlm_cooldown_ms": 8000, "asr_min_chars": 3}}
    )
    assert calibration.semantic_trigger.asr_min_chars == 3
    with pytest.raises(ValueError):
        HostCalibrationConfig.model_validate({"semantic_trigger": {"no_such_key": 1}})
