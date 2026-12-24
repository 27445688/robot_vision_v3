"""Tests for upgraded v2 PersonFaceReIDFusion: voting, turn-away hold, ReID recovery, uniqueness."""

from __future__ import annotations

import numpy as np

from vision_v3.config import IdentityThresholds
from vision_v3.core.types import Box, FaceObservation, HeadPose, Person3D
from vision_v3.perception.fusion import PersonFaceReIDFusion


def _unit(seed: int, dim: int = 32) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_voting_turn_away_hold_and_reid_reentry_recovery() -> None:
    fusion = PersonFaceReIDFusion()
    thresh = IdentityThresholds(face_vote_window=4, face_min_votes=2, reid_similarity_threshold=0.8)
    face_vec = _unit(101)
    reid_vec = _unit(202)
    body_box = Box(150, 50, 400, 450)
    face_box = Box(225, 70, 325, 180)

    def matcher(emb: np.ndarray) -> tuple[str | None, float, float]:
        sim = float(np.dot(emb, face_vec))
        return ("张三", sim, 0.35) if sim > 0.7 else (None, 0.1, 0.0)

    # Frame 1 & 2: accumulate 2 votes -> confirmed as 张三
    for t in (1000, 1100):
        p = Person3D("person_1", 1, body_box, 0.95, reid_embedding=reid_vec)
        f = FaceObservation(face_box, 0.95, embedding=face_vec)
        out = fusion.update(people=[p], faces=[f], now_ms=t, thresholds=thresh, matcher=matcher)
    assert out[0].name == "张三" and out[0].identity_state == "identified"

    # Frame 3: person turns completely away (no face detected) -> name held on body track
    p_back = Person3D("person_1", 1, body_box, 0.95, reid_embedding=reid_vec)
    out_back = fusion.update(people=[p_back], faces=[], now_ms=5000, thresholds=thresh, matcher=matcher)
    assert out_back[0].name == "张三" and out_back[0].identity_state == "identified"

    # Frame 4: person leaves & returns with a brand-new ByteTrack ID (track 99) and still turned away -> OSNet ReID recovers 张三!
    p_return = Person3D("person_99", 99, Box(160, 55, 410, 455), 0.92, reid_embedding=reid_vec)
    out_return = fusion.update(people=[p_return], faces=[], now_ms=12000, thresholds=thresh, matcher=matcher)
    assert out_return[0].name == "张三" and out_return[0].identity_state == "identified"


def test_same_frame_uniqueness_prevents_duplicate_names() -> None:
    fusion = PersonFaceReIDFusion()
    thresh = IdentityThresholds(face_vote_window=2, face_min_votes=1)
    face_vec = _unit(303)

    def matcher(_emb: np.ndarray) -> tuple[str | None, float, float]:
        return ("李四", 0.88, 0.2)

    p1 = Person3D("person_1", 1, Box(20, 40, 220, 440), 0.95)
    p2 = Person3D("person_2", 2, Box(360, 40, 560, 440), 0.95)
    f1 = FaceObservation(Box(70, 60, 160, 160), 0.96, embedding=face_vec)
    f2 = FaceObservation(Box(410, 60, 500, 160), 0.90, embedding=face_vec)

    out = fusion.update(people=[p1, p2], faces=[f1, f2], now_ms=1000, thresholds=thresh, matcher=matcher)
    names = [p.name for p in out if p.name]
    assert names == ["李四"]


def test_trackless_iou_assignment_is_one_to_one_and_preserves_face_on_skip() -> None:
    from vision_v3.inference.backends import _synthetic_keypoints_for_box

    fusion = PersonFaceReIDFusion()
    thresh = IdentityThresholds(face_vote_window=2, face_min_votes=1)
    face_vec = _unit(404)

    def matcher(_emb: np.ndarray) -> tuple[str | None, float, float]:
        return ("王五", 0.90, 0.25)

    # Frame 1: one trackless person (as emitted by RF-DETR with track_id=None) gets identified
    b1 = Box(100, 50, 300, 450)
    p1 = Person3D("tmp_1", None, b1, 0.95, keypoints=_synthetic_keypoints_for_box(b1))
    f1 = FaceObservation(Box(160, 70, 240, 170), 0.96, embedding=face_vec, liveness_ok=True, liveness_depth_std_m=0.03)
    out1 = fusion.update(people=[p1], faces=[f1], now_ms=1000, thresholds=thresh, matcher=matcher)
    pid1 = out1[0].person_id
    assert out1[0].name == "王五" and out1[0].identity_state == "identified"

    # Frame 2: two heavily overlapping trackless boxes BOTH have IoU > 0.35 with b1 -> MUST receive distinct IDs!
    b_near_a = Box(105, 52, 305, 452)
    b_near_b = Box(155, 55, 355, 455)
    assert b_near_a.iou(b1) > 0.35 and b_near_b.iou(b1) > 0.35
    out2 = fusion.update(
        people=[
            Person3D("tmp_a", None, b_near_a, 0.94, keypoints=_synthetic_keypoints_for_box(b_near_a)),
            Person3D("tmp_b", None, b_near_b, 0.91, keypoints=_synthetic_keypoints_for_box(b_near_b)),
        ],
        faces=[],
        now_ms=1100,
        thresholds=thresh,
        matcher=matcher,
    )
    assert out2[0].person_id == pid1
    assert out2[1].person_id != pid1
    # When SCRFD actually ran (face_reid_skipped=False) and saw no face, person.face stays None
    assert out2[0].face is None

    # Frame 3: single identified person on FaceReID-skipped frame -> RTMW face68 synthesizes continuous face_bbox!
    out3 = fusion.update(
        people=[Person3D("tmp_c", None, b_near_a, 0.95, keypoints=_synthetic_keypoints_for_box(b_near_a))],
        faces=[],
        now_ms=1200,
        thresholds=thresh,
        matcher=matcher,
        face_reid_skipped=True,
    )
    assert out3[0].person_id == pid1
    assert out3[0].identity_state == "identified"
    assert out3[0].face is not None and out3[0].face.box.is_valid()
    assert out3[0].face.liveness_ok is True
    assert out3[0].face.liveness_depth_std_m == 0.03


_SEAT = Box(150, 50, 400, 450)
_ALICE = _unit(1, 512)
_OUTFIT = _unit(2, 512)


def _similar(vec: np.ndarray, cosine: float, seed: int) -> np.ndarray:
    """Unit vector with an exact cosine similarity to ``vec``."""
    noise = _unit(seed, vec.shape[0])
    noise = noise - (noise @ vec) * vec
    noise /= np.linalg.norm(noise)
    return (cosine * vec + np.sqrt(1.0 - cosine**2) * noise).astype(np.float32)


def _match_alice(emb: np.ndarray) -> tuple[str | None, float, float]:
    # Like TenantFaceGallery.match: the best name is returned however low its score is
    score = float(emb @ _ALICE)
    return "Alice", score, score


class _Seat:
    """Feeds one person per call into the fusion at 15 FPS."""

    def __init__(self) -> None:
        self.fusion = PersonFaceReIDFusion()
        self.now_ms = 1000

    def see(
        self,
        track: int,
        *,
        face: float | None,
        body: np.ndarray = _OUTFIT,
        yaw: float = 0.0,
        face_px: float = 100.0,
        frames: int = 1,
    ) -> str | None:
        """Show ``frames`` frames of a face with similarity ``face`` to Alice (None = not visible)."""
        person = None
        for _ in range(frames):
            self.now_ms += 67
            person = Person3D("tmp", track, _SEAT, 0.9, reid_embedding=body)
            person.head_pose = HeadPose(yaw, 0.0, 0.0, abs(yaw) <= 28.0, 0.9)
            faces = []
            if face is not None:
                box = Box(275 - face_px / 2, 70, 275 + face_px / 2, 70 + face_px)
                faces = [FaceObservation(box, 0.9, embedding=_similar(_ALICE, face, seed=self.now_ms))]
            self.fusion.update(
                people=[person], faces=faces, now_ms=self.now_ms, thresholds=IdentityThresholds(), matcher=_match_alice
            )
        assert person is not None
        return person.name


def test_similar_clothes_never_override_a_clear_face() -> None:
    seat = _Seat()
    assert seat.see(1, face=0.6, frames=8) == "Alice"
    look_alike = _similar(_OUTFIT, 0.85, seed=7)

    # Alice leaves; a stranger dressed like her sits down facing the robot, then turns away
    seat.now_ms += 5000
    assert seat.see(2, face=0.05, body=look_alike) is None
    assert seat.see(2, face=0.05, body=look_alike, frames=60) is None
    assert seat.see(2, face=None, body=look_alike, frames=60) is None

    # Entering with the back turned, clothes are the only evidence; the first clear face corrects it
    assert seat.see(3, face=None, body=look_alike) == "Alice"
    assert seat.see(3, face=0.05, body=look_alike) is None
    assert seat.see(3, face=None, body=look_alike, frames=60) is None

    # The veto belongs to that face, not to the seat: Alice herself is still recognised there
    assert seat.see(3, face=0.6, frames=4) == "Alice"


def test_side_on_distant_or_blurred_face_does_not_cost_a_known_person_their_name() -> None:
    for view in ({"yaw": 65.0}, {"face_px": 30.0}):
        seat = _Seat()
        assert seat.see(1, face=0.6, frames=8) == "Alice"
        assert seat.see(1, face=0.1, frames=150, **view) == "Alice"  # 10 s without a usable face
        seat.now_ms += 5000
        assert seat.see(2, face=0.1, **view) == "Alice"  # re-entry recovers through clothes

    seat = _Seat()
    assert seat.see(1, face=0.6, frames=8) == "Alice"
    for _ in range(20):
        assert seat.see(1, face=0.1) == "Alice"  # isolated blurred frame
        assert seat.see(1, face=0.6, frames=4) == "Alice"


def test_seat_takeover_revokes_the_previous_name_for_good() -> None:
    seat = _Seat()
    assert seat.see(1, face=0.6, frames=8) == "Alice"
    # Somebody else slides into the same body track, in entirely different clothes
    other_clothes = _unit(9, 512)
    assert seat.see(1, face=0.05, body=other_clothes, frames=1) == "Alice"
    assert seat.fusion.has_face_conflict("person_1") is True
    assert seat.see(1, face=0.05, body=other_clothes, frames=IdentityThresholds().face_min_votes - 1) is None
    assert seat.see(1, face=None, body=other_clothes, frames=150) is None
    # Their clothes were not learned as Alice's while her name was still on the track
    seat.now_ms += 5000
    assert seat.see(2, face=None, body=other_clothes) is None


def test_confirmed_face_keeps_its_name_next_to_a_look_alike() -> None:
    seat = _Seat()
    assert seat.see(1, face=0.6, frames=8) == "Alice"
    alice = Person3D("a", 1, _SEAT, 0.9, reid_embedding=_OUTFIT)
    # Body similarity 0.9 is a larger number than face similarity 0.6, but weaker evidence
    look_alike = Person3D("b", 2, Box(500, 50, 750, 450), 0.9, reid_embedding=_similar(_OUTFIT, 0.9, seed=8))
    face = FaceObservation(Box(225, 70, 325, 170), 0.9, embedding=_similar(_ALICE, 0.6, seed=9))
    seat.fusion.update(
        people=[alice, look_alike],
        faces=[face],
        now_ms=seat.now_ms + 67,
        thresholds=IdentityThresholds(),
        matcher=_match_alice,
    )
    assert (alice.name, look_alike.name) == ("Alice", None)
