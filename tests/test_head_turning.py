"""A robot turns its head to whoever V3 follows. That must not make people who sit still look like passers-by."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from pathlib import Path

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
from vision_v3.core.types import Box, Person3D, StereoFrame
from vision_v3.inference.backends import (
    DetPoseRawOutput,
    FaceReIDRawOutput,
    FakeDetPoseBackend,
    FakeFaceReIDBackend,
    RawPersonDetPose,
)
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.perception.camera_motion import CameraMotion
from vision_v3.perception.fusion import PersonFaceReIDFusion
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient
from vision_v3.session.manager import SessionManager
from vision_v3.session.robot_session import FrameStepResult, RobotSession

FPS = 12
FOCAL_PX = 640.0


def _room(seed: int = 3) -> np.ndarray:
    """Furniture of all sizes along a wall that is much wider than the picture."""
    rng = np.random.default_rng(seed)
    wall = np.full((900, 5000), 120.0, np.float32)
    for size in (260, 120, 50):
        for _ in range(60_000 // size):
            y, x = rng.integers(0, 900), rng.integers(0, 5000)
            wall[y : y + size, x : x + int(size * rng.uniform(0.4, 1.6))] = rng.uniform(20, 235)
    return wall


ROOM = _room()
NOISE = np.random.default_rng(5).normal(0.0, 4.0, (800, 1400)).astype(np.float32)


def _picture(x: float, y: float = 90, *, light: float = 1.0, seed: int = 0) -> np.ndarray:
    """What a camera sees that looks at this part of the wall, with some noise."""
    part = ROOM[round(y) : round(y) + 720, round(x) : round(x) + 1280] * light
    part = part + NOISE[seed % 80 :, seed * 7 % 120 :][:720, :1280]
    return np.repeat(np.clip(part, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


def _turning(pictures: list[np.ndarray], people: Callable[[int], list[Box]] = lambda _i: []) -> list[bool]:
    camera = CameraMotion()
    return [camera.is_turning(p, people(i), 10_000 + round(i * 1000 / FPS)) for i, p in enumerate(pictures)]


@pytest.mark.parametrize("px_per_s", [-40, 60, 250, -700, 1500, -3000])
def test_a_turning_camera_is_noticed_at_once_and_only_while_it_turns(px_per_s: float) -> None:
    turned = [2000 + px_per_s * i / FPS for i in range(9)]
    seen = _turning([_picture(x, seed=i) for i, x in enumerate([turned[0]] * 8 + turned + [turned[-1]] * 14)])
    assert not any(seen[:9])
    assert all(seen[11:17])
    assert not any(seen[20:])  # and a quarter of a second longer


def test_only_the_background_tells_whether_the_camera_turns() -> None:
    walker = [Box(150 + 60 * i, 100, 550 + 60 * i, 720) for i in range(12)]

    def with_walker(i: int) -> np.ndarray:
        picture = _picture(1000, seed=i)
        box = walker[i]
        picture[100:720, int(box.x1) : int(box.x2)] = _picture(3000, seed=i)[100:720, :400]
        return picture

    def with_screen(i: int) -> np.ndarray:
        picture = _picture(1000, seed=i)
        picture[60:300, 700:1180] = _picture(3000 + 30 * i, seed=i)[:240, :480]
        return picture

    assert not any(_turning([with_walker(i) for i in range(12)], lambda i: [walker[i]]))
    assert not any(_turning([with_screen(i) for i in range(12)]))  # a film is on
    assert not any(_turning([_picture(1000, light=0.6 if i % 6 > 2 else 1.0, seed=i) for i in range(12)])[1:3])
    assert not any(_turning([_picture(1000, 60 + 20 * abs(6 - i), seed=i) for i in range(13)]))  # nods
    assert not any(_turning([np.full((720, 1280, 3), 90 + i, np.uint8) for i in range(12)]))  # a bare wall


@pytest.mark.parametrize(("width", "height"), [(720, 1280), (641, 359), (320, 240), (60, 40), (8, 8)])
def test_pictures_of_any_size_can_be_compared(width: int, height: int) -> None:
    pictures = [np.resize(_picture(1000 + 12 * i, seed=i), (height, width, 3)) for i in range(4)]
    assert len(_turning(pictures, lambda _i: [Box(-5, -5, width + 9.0, 20)])) == 4
    assert _turning([pictures[0], pictures[1][:, : width // 2], pictures[2]]) == [False] * 3


def test_pictures_far_apart_in_time_say_nothing() -> None:
    camera = CameraMotion()
    assert not any(camera.is_turning(_picture(1000 + 80 * i, seed=i), [], 10_000 + 1000 * i) for i in range(6))


def test_nobody_counts_as_moving_while_the_head_turns_nor_right_after_it() -> None:
    fusion = PersonFaceReIDFusion()

    def seen_at(frame: int, x: float, *, head_moving: bool = False) -> Person3D:
        person = Person3D(person_id="", body_track_id=1, body_box=Box(x, 200, x + 90, 420), confidence=0.9)
        now_ms = 10_000 + 100 * frame
        thresholds = HostCalibrationConfig().identity
        return fusion.update(people=[person], faces=[], now_ms=now_ms, thresholds=thresholds, head_moving=head_moving)[0]

    assert [seen_at(i, 900 - 30 * i).motion_state for i in range(4)] == ["stationary"] + ["moving_left"] * 3
    assert {seen_at(i, 900 - 60 * i, head_moving=True).motion_state for i in range(4, 9)} == {"unknown"}
    assert {seen_at(i, 420).motion_state for i in range(9, 14)} <= {"stationary"}


class _NoFaces(FakeFaceReIDBackend):
    def infer_batch(self, items, bucket_size):
        return [FaceReIDRawOutput(faces=[], body_reid_embeddings=[]) for _ in items]


def _session(tmp_path: Path, scene: Callable[[np.ndarray], DetPoseRawOutput]) -> RobotSession:
    config = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool=GpuPoolConfig(stereo_depth=StereoDepthPoolConfig(backend="disabled")),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(path=str(tmp_path / "faces.sqlite3")),
    )
    pool = SharedGpuInferencePool(
        config.gpu_pool,
        det_pose_backend=FakeDetPoseBackend(scene_provider=scene),
        face_reid_backend=_NoFaces(),
    )
    vlm = UnifiedSemanticService(config.semantic_vlm, client=FakeVlmClient())
    return SessionManager(config, gpu_pool=pool, semantic_service=vlm).get_or_create("r")


async def _show(session: RobotSession, i: int, picture: np.ndarray, *, head_moving: bool = False) -> FrameStepResult:
    now_ms = 10_000_000 + round(i * 1000 / FPS)
    session.clock_ms = lambda: now_ms
    return await session.process_frame(StereoFrame("r", i + 1, now_ms, now_ms, picture, head_moving=head_moving))


def test_a_board_that_says_its_head_is_moving_is_believed(tmp_path: Path) -> None:
    now = {"x": 0.0}

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        box = Box(now["x"], 200, now["x"] + 60, 420)
        return DetPoseRawOutput(people=[RawPersonDetPose(box=box, confidence=0.8, track_id=1)], objects=[])

    async def states(head_moving: bool) -> set[str]:
        session = _session(tmp_path / str(head_moving), scene)
        seen = []
        for i in range(8):
            now["x"] = 900.0 - 40 * i
            step = await _show(session, i, _picture(1000, seed=i), head_moving=head_moving)
            seen.append(step.snapshot.people[0].motion_state)
        return set(seen[2:])

    assert asyncio.run(states(False)) == {"moving_left"}
    assert asyncio.run(states(True)) == {"unknown"}


def test_a_head_that_follows_v3_looks_at_whoever_walks_past_and_not_at_people_who_sit_there(tmp_path: Path) -> None:
    """The whole loop: picture, V3, the head turns to whom V3 follows, next picture."""
    sitting = {1: (-22.0, 5.2), 2: (-3.0, 6.0), 3: (17.0, 5.6)}  # degrees to the side, metres
    view = {"yaw": 0.0, "t": 0.0}

    def scene(_image: np.ndarray) -> DetPoseRawOutput:
        people = {i: (math.radians(a), 0.45 / z, 1.0 / z) for i, (a, z) in sitting.items()}
        if 3.0 <= view["t"] <= 9.0:  # at 1.4 m/s, 4.5 m away
            people[9] = (math.atan((4.6 - (view["t"] - 3.0) * 1.4) / 4.5), 0.45 / 4.5, 1.65 / 4.5)
        out = []
        for track_id, (angle, wide, tall) in people.items():
            x = 640 + (angle - view["yaw"]) * FOCAL_PX
            if 40 < x < 1240:
                w, h = wide * FOCAL_PX, tall * FOCAL_PX
                box = Box(x - w / 2, 380 - h / 2, x + w / 2, 380 + h / 2)
                out.append(RawPersonDetPose(box=box, confidence=0.8, track_id=track_id))
        return DetPoseRawOutput(people=out, objects=[])

    session = _session(tmp_path, scene)

    async def run() -> tuple[list[str | None], list[str]]:
        followed: list[str | None] = []
        passing: list[str] = []
        wanted: list[float] = []
        for i in range(14 * FPS):
            view["t"] = i / FPS
            step = await _show(session, i, _picture(1800 + view["yaw"] * FOCAL_PX, seed=i))
            passing += [e.split(":")[1] for e in step.attention.events if e.startswith("person_passing")]
            command = step.gaze_command
            followed.append(command.target_person_id)
            box = command.body_box
            wanted.append(0.0 if box is None else view["yaw"] + ((box.x1 + box.x2) / 2 - 640) / FOCAL_PX)
            goal = wanted[-3] if i > 1 else 0.0  # the head needs a moment
            view["yaw"] += max(-0.13, min(0.13, (goal - view["yaw"]) * 0.5))  # 90 degrees per second at most
        return followed, passing

    followed, passing = asyncio.run(run())
    assert set(followed) == {None, "person_9"}
    assert passing == ["person_9"]
    changes = sum(a != b for a, b in zip(followed, followed[1:], strict=False))
    assert followed.count("person_9") >= 4 * FPS and changes == 2
