"""Tests for upgraded v2 PersonFaceReIDFusion: voting, turn-away hold, ReID recovery, uniqueness."""

from __future__ import annotations

import numpy as np

from vision_v3.config import IdentityThresholds
from vision_v3.core.types import Box, FaceObservation, Person3D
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
