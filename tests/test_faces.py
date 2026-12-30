"""The people V3 knows by their face: getting to know them, recognising and forgetting them."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vision_v3.config import (
    FaceReIDPoolConfig,
    GalleryConfig,
    GpuPoolConfig,
    RobotProfile,
    RobotRegistryConfig,
    SemanticVlmConfig,
    ServerConfig,
    ServiceConfig,
    StereoDepthPoolConfig,
)
from vision_v3.contracts.messages import AsrEvent, VisionDirective
from vision_v3.core.types import Box, StereoFrame
from vision_v3.gallery import FaceLibrary
from vision_v3.gallery import enrollment as learning
from vision_v3.inference.backends import (
    DetPoseRawOutput,
    FakeDetPoseBackend,
    RawPersonDetPose,
    _synthetic_keypoints_for_box,
)
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient, VlmResponse
from vision_v3.session.manager import SessionManager

LEFT, RIGHT = Box(80, 100, 560, 700), Box(720, 100, 1200, 700)
MING, HONG = (30, 60, 200), (200, 90, 20)  # a painted colour stands for a face


def _picture(people: dict[Box, tuple[int, int, int]], *, side_on: bool = False) -> np.ndarray:
    image = np.full((720, 1280, 3), 110, np.uint8)
    for box, colour in people.items():
        area = box.to_int()
        image[area["y1"] : area["y2"], area["x1"] : area["x2"]] = colour
    image[0, 0] = 255 if side_on else 0
    return image


def _scene(image: np.ndarray) -> DetPoseRawOutput:
    there = [box for box in (LEFT, RIGHT) if image[400, int(box.center[0])].tolist() != [110, 110, 110]]
    yaw = 70.0 if image[0, 0, 0] else 0.0
    return DetPoseRawOutput(
        people=[RawPersonDetPose(box, 0.93, _synthetic_keypoints_for_box(box, yaw_deg=yaw)) for box in there]
    )


class _Vlm(FakeVlmClient):
    def __init__(self) -> None:
        super().__init__()
        self.go_on = asyncio.Event()
        self.go_on.set()

    async def analyze(self, image_bgr, *, system_prompt, user_prompt, timeout_s=None, closeups_bgr=()) -> VlmResponse:
        self.calls += 1
        self.last_user_prompt = user_prompt
        await self.go_on.wait()
        answer = {"semantic_answer": "【1】在看你", "scene_summary": "【1】坐在桌前。", "person_emotions": {}}
        return VlmResponse(text="", structured=answer, model="m", provider="fake", latency_ms=1.0)


class _Robot:
    """One robot's camera on a clock the test controls."""

    def __init__(self, manager: SessionManager, robot_id: str) -> None:
        self.session = manager.get_or_create(robot_id)
        self.now_ms = 10_000_000
        self.session.clock_ms = lambda: self.now_ms
        self._frame_id = 0

    async def sees(self, people: dict[Box, tuple[int, int, int]], seconds: float = 0.1, **look: Any) -> dict[Box, Any]:
        """Show this for a while; afterwards, what each of them is called."""
        for _ in range(max(1, round(seconds * 10))):
            self.now_ms += 100
            self._frame_id += 1
            step = await self.session.process_frame(
                StereoFrame(self.session.robot_id, self._frame_id, self.now_ms, self.now_ms, _picture(people, **look))
            )
        return {box: p.name for p in step.snapshot.people for box in people if box.iou(p.body_box) > 0.9}

    async def do(self, action: str, name: str | None = None, **fields: Any) -> dict[str, Any]:
        return await self.session.handle_directive(
            VisionDirective(robot_id="r", request_id="q", action=action, target_name=name, **fields)
        )

    async def remember(self, name: str, *pictures: dict[Box, tuple[int, int, int]], **fields: Any) -> dict[str, Any]:
        """Ask for it and show the pictures, half a second each and the last one for as long as V3 is learning."""
        asked = asyncio.create_task(self.do("remember_face", name, **fields))
        await asyncio.sleep(0)
        for people in pictures[:-1]:
            await self.sees(people, 0.5)
        while not asked.done():
            enrollment = self.session._enrollment
            if enrollment is not None and not enrollment.complete.is_set():
                await self.sees(pictures[-1])
            await asyncio.sleep(0)  # saving takes its time, on some disks more than on others
        return asked.result()


@pytest.fixture
def robots(tmp_path: Path):
    """``robots("a", "b", ...)`` after a (re)start of V3; "x" belongs to somebody else."""
    managers: list[SessionManager] = []

    def start(*robot_ids: str) -> list[_Robot]:
        config = ServerConfig(
            service=ServiceConfig(clock_log_path=None),
            gpu_pool=GpuPoolConfig(stereo_depth=StereoDepthPoolConfig(backend="disabled")),
            semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=True),
            gallery=GalleryConfig(path=str(tmp_path / "deeper" / "faces.sqlite3")),
        )
        managers.append(
            SessionManager(
                config,
                robot_registry=RobotRegistryConfig(robots={"x": RobotProfile(tenant_id="somebody_else")}),
                gpu_pool=SharedGpuInferencePool(
                    config.gpu_pool, det_pose_backend=FakeDetPoseBackend(scene_provider=_scene)
                ),
                semantic_service=UnifiedSemanticService(config.semantic_vlm, client=_Vlm()),
            )
        )
        return [_Robot(managers[-1], robot_id) for robot_id in robot_ids]

    yield start
    for manager in managers:
        manager.close()


def test_who_looks_into_the_camera_is_remembered_by_all_robots_of_the_tenant(robots) -> None:
    async def run() -> None:
        a, b, x = robots("a", "b", "x")
        assert await a.sees({LEFT: MING}, 1.0) == {LEFT: None}
        looked, started_ms = a.session.state_snapshot()["face_reid_runs"], a.now_ms
        result = await a.remember("小明", {LEFT: MING})
        assert result == {
            "request_id": "q", "action": "remember_face", "ok": True, "person_id": "person_1", "name": "小明", "views": 10
        }
        took_ms = a.now_ms - started_ms
        assert 1800 <= took_ms <= 2200  # views from two seconds, not ten times the same instant
        assert a.session.state_snapshot()["face_reid_runs"] - looked == took_ms / 100  # on every frame
        assert await a.sees({LEFT: MING}) == {LEFT: "小明"}  # at once
        assert (await a.do("list_faces"))["people"][0]["name"] == "小明"

        assert await b.sees({RIGHT: MING}, 1.0) == {RIGHT: "小明"}
        assert await b.sees({RIGHT: MING, LEFT: HONG}, 1.0) == {RIGHT: "小明", LEFT: None}
        assert await x.sees({LEFT: MING}, 1.0) == {LEFT: None} and (await x.do("list_faces"))["people"] == []

        (after_restart,) = robots("a")
        assert await after_restart.sees({LEFT: MING}, 1.0) == {LEFT: "小明"}

    asyncio.run(run())


def test_who_is_forgotten_is_a_stranger_at_once_and_everywhere(robots, tmp_path: Path) -> None:
    async def run() -> None:
        a, b, x = robots("a", "b", "x")
        for robot in (a, x):
            await robot.sees({LEFT: MING}, 0.5)
            assert (await robot.remember("小明", {LEFT: MING}))["ok"] is True
            await robot.sees({LEFT: MING}, 1.0)
        await b.sees({LEFT: MING}, 1.0)
        assert await b.sees({LEFT: MING}, 2.0, side_on=True) == {LEFT: "小明"}  # turned away, still followed
        file = tmp_path / "deeper" / "faces.sqlite3"
        view = a.session.faces._tenants["default"]["小明"].vectors[0].tobytes()
        kept = file.read_bytes().count(view)
        for robot in (a, b):
            seen_before = await _say(robot, "你认得我吗")
            assert "（小明）" in seen_before.semantic_answer and seen_before.people[0].name == "小明"
            assert "小明" in str(robot.session.state_snapshot())

        assert await a.do("forget_face", "小明") == {
            "request_id": "q", "action": "forget_face", "ok": True, "name": "小明"
        }
        for robot in (a, b):  # also at the other robot, and with a picture from before
            assert "小明" not in str(robot.session.state_snapshot())
            asked = await _say(robot, "现在还认得我吗")
            prompt = robot.session.semantic_service.client.last_user_prompt
            assert "你认得我吗" not in prompt and "小明" not in prompt + asked.model_dump_json()
        assert await a.sees({LEFT: MING}, 3.0) == {LEFT: None}
        assert await b.sees({LEFT: MING}, side_on=True) == {LEFT: None}
        assert await b.sees({LEFT: MING}, 3.0) == {LEFT: None}
        assert file.read_bytes().count(view) == kept // 2 > 0  # only the other tenant's are left on the disk
        assert (await a.do("forget_face", "小明"))["error"] == "not_known"
        assert await x.sees({LEFT: MING}, 1.0) == {LEFT: "小明"}

        assert (await a.remember("小明明", {LEFT: MING}))["ok"] is True  # and can be remembered again

    asyncio.run(run())


def test_who_is_forgotten_during_a_look_is_not_named_by_its_answer(robots) -> None:
    async def run() -> None:
        (a,) = robots("a")
        vlm = a.session.semantic_service.client
        await a.sees({LEFT: MING}, 0.5)
        assert (await a.remember("小明", {LEFT: MING}))["ok"] is True
        await a.sees({LEFT: MING}, 1.0)
        assert "（小明）" in (await _say(a, "你认得我吗")).semantic_answer
        vlm.go_on.clear()
        looks = vlm.calls
        asked = asyncio.create_task(_say(a, "忘了我吧"))
        while vlm.calls == looks:
            await asyncio.sleep(0)
        assert a.session.faces.forget("default", "小明") is True  # as the HTTP interface does it
        vlm.go_on.set()
        assert "小明" not in (await asked).model_dump_json() + vlm.last_user_prompt
        assert vlm.calls == looks + 2

    asyncio.run(run())


async def _say(robot: _Robot, text: str):
    return await robot.session.handle_asr(AsrEvent(robot_id="r", utterance_id=text, text=text))


def test_only_the_face_that_was_meant_is_remembered(robots) -> None:
    async def run() -> None:
        (a,) = robots("a")
        both = {LEFT: MING, RIGHT: HONG}
        await a.sees(both, 1.0)
        right = next(p.person_id for p in a.session.frame_ring.latest().people if p.body_box.x1 == RIGHT.x1)
        assert (await a.remember("小红", both, target_person_id=right))["person_id"] == right
        assert await a.sees(both, 1.0) == {LEFT: None, RIGHT: "小红"}

        # Somebody else's face in the same place for a moment does not get mixed in
        stranger = (90, 200, 90)
        (a,) = robots("a")
        await a.sees({LEFT: MING}, 0.5)
        assert (await a.remember("小明", {LEFT: MING}, {LEFT: stranger}, {LEFT: MING}))["ok"] is True
        assert await a.sees({RIGHT: stranger}, 1.0) == {RIGHT: None}
        vectors = a.session.faces._tenants["default"]["小明"].vectors
        assert float((vectors @ vectors.T).min()) > 0.99

    asyncio.run(run())


def test_says_why_a_face_was_not_remembered(robots, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        (a,) = robots("a")
        assert (await a.do("remember_face", "小明"))["error"] == "no_frame"
        await a.sees({})
        assert (await a.do("remember_face", "小明"))["error"] == "no_person"
        for name in (None, " ", "小\n明", "【1】", "很" * 41):
            assert (await a.do("remember_face", name))["error"] == "invalid_name"

        await a.sees({LEFT: MING}, 0.5, side_on=True)
        monkeypatch.setattr(learning, "TIME_LIMIT_S", 0.3)
        asked = asyncio.create_task(a.do("remember_face", "小明"))
        await asyncio.sleep(0)
        assert (await a.do("remember_face", "小红"))["error"] == "busy"
        while not asked.done():
            await a.sees({LEFT: MING}, side_on=True)
            await asyncio.sleep(0)
        assert asked.result()["error"] == "face_not_clear"
        monkeypatch.undo()

        assert (await a.remember("小明", {LEFT: MING}))["ok"] is True  # nothing is left over from that
        await a.sees({LEFT: MING})
        assert await a.do("remember_face", "小强") == {
            "request_id": "q", "action": "remember_face", "ok": False, "error": "already_known", "name": "小明"
        }
        await a.sees({}, 5.0)
        await a.sees({RIGHT: HONG}, 0.5)
        assert (await a.remember("小明", {RIGHT: HONG}))["error"] == "name_taken"
        assert [person["name"] for person in (await a.do("list_faces"))["people"]] == ["小明"]

    asyncio.run(run())


def test_library_compares_people_by_their_best_views_and_only_within_one_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    face, other = rng.standard_normal((2, 512)).astype(np.float32)
    turned = face + 0.9 * rng.standard_normal(512).astype(np.float32)
    path = tmp_path / "faces.sqlite3"
    library = FaceLibrary(path, model="arcface_w600k_r50", embed=lambda photo: None if photo.max() == 0 else face)
    assert library.match("t", face) == (None, 0.0, 0.0) and not path.exists()
    library.remember("t", "小明", [face, face, face, -face])  # one useless view must not spoil it
    library.remember("t", "小红", [other])
    name, score, margin = library.match("t", 3 * turned)
    assert name == "小明" and 0.6 < score < 0.85 and margin > 0.4
    with pytest.raises(ValueError, match="no face"):
        library.remember_photos("t", "小强", [np.zeros((9, 9, 3), np.uint8)])

    again = FaceLibrary(path, model="arcface_w600k_r50", embed=lambda _photo: None)
    assert [(p["name"], p["views"]) for p in again.people("t")] == [("小明", 4), ("小红", 1)] and again.match("t", face)[0] == "小明"
    assert FaceLibrary(path, model="adaface_r100", embed=lambda _photo: None).people("t") == []


def test_settings_of_the_earlier_library_do_not_stop_v3_from_starting() -> None:
    old = {"root": "data/galleries", "state_root": "runtime_state/galleries", "embedding_model": "arcface_w600k_r50"}
    assert ServerConfig.model_validate({"gallery": old}).gallery.path == "data/faces.sqlite3"
    for engine in ("models/arcface_w600k_r50_fp16.engine", "models/arcface_w600k_r50.onnx"):
        config = FaceReIDPoolConfig(backend="tensorrt", face_recog_model=engine)
        assert config.recognition_model == "arcface_w600k_r50"  # another file format is no other face
