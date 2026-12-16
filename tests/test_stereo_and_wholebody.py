"""Tests for Global-Shutter SxS stereo 3D geometry, liveness anti-spoofing, and RTMW 133-pt cues."""

from __future__ import annotations

import numpy as np

from edge_sender.stereo_sxs import pack_sxs_stereo
from vision_v3.config import StereoCameraProfile, WholeBodyThresholds
from vision_v3.core.types import Box, Detection3D, Person3D, Vec3
from vision_v3.inference.backends import _synthetic_keypoints_for_box
from vision_v3.perception.stereo import (
    camera_to_robot_angles,
    check_face_liveness,
    split_sxs_stereo,
    triangulate_disparity,
)
from vision_v3.perception.wholebody_geometry import (
    LipActivityTracker,
    associate_held_objects_3d,
    estimate_head_pose,
    extract_hand_gestures,
)


def test_sxs_pack_split_and_exact_stereo_triangulation() -> None:
    left = np.full((480, 640, 3), 10, dtype=np.uint8)
    right = np.full((480, 640, 3), 200, dtype=np.uint8)
    packed = pack_sxs_stereo(left, right)
    assert packed.shape == (480, 1280, 3)
    l2, r2 = split_sxs_stereo(packed)
    assert l2.shape == (480, 640, 3) and int(l2[0, 0, 0]) == 10
    assert r2.shape == (480, 640, 3) and int(r2[0, 0, 0]) == 200

    profile = StereoCameraProfile(fx=620.0, fy=620.0, cx=320.0, cy=240.0, baseline_m=0.065)
    # Disparity = 40.3 px -> Z = 620 * 0.065 / 40.3 = 1.000 m
    vec = triangulate_disparity(320.0, 240.0, 320.0 - 40.3, profile)
    assert vec is not None
    assert abs(vec.z - 1.0) < 1e-3
    assert abs(vec.x) < 1e-3
    az, el = camera_to_robot_angles(vec, neck_yaw_deg=15.0, neck_pitch_deg=-5.0, profile=profile)
    assert abs(az - 15.0) < 0.1
    assert abs(el - (-5.0)) < 0.1


def test_stereo_liveness_rejects_flat_photo_and_accepts_3d_face() -> None:
    fbox = Box(220, 120, 380, 300)
    # Flat screen / printed photo at 1.0m -> near-zero depth variance
    flat_depth = np.full((480, 640), 1.0, dtype=np.float32)
    ok_flat, std_flat = check_face_liveness(flat_depth, fbox, frame_width=640, frame_height=480, min_depth_std_m=0.015)
    assert ok_flat is False
    assert std_flat is not None and std_flat < 0.001

    # Real 3D face with nose protrusion (0.94m) and cheeks (1.02m)
    real_depth = np.full((480, 640), 1.02, dtype=np.float32)
    real_depth[180:250, 270:330] = 0.95
    ok_real, std_real = check_face_liveness(real_depth, fbox, frame_width=640, frame_height=480, min_depth_std_m=0.015)
    assert ok_real is True
    assert std_real is not None and std_real >= 0.015


def test_wholebody_head_pose_lip_activity_and_single_finger() -> None:
    box = Box(180, 60, 460, 460)
    profile = StereoCameraProfile()
    thresh = WholeBodyThresholds()

    # Frontal facing vs turned away
    kpts_front = _synthetic_keypoints_for_box(box, yaw_deg=0.0, single_finger=True)
    pose_front = estimate_head_pose(kpts_front, frame_width=640, frame_height=480, profile=profile, thresholds=thresh)
    assert pose_front is not None and pose_front.facing_robot is True

    kpts_side = _synthetic_keypoints_for_box(box, yaw_deg=60.0)
    pose_side = estimate_head_pose(kpts_side, frame_width=640, frame_height=480, profile=profile, thresholds=thresh)
    assert pose_side is not None and pose_side.facing_robot is False

    # Single finger gesture directly from 21 hand keypoints (no MediaPipe)
    gestures, ratio = extract_hand_gestures(kpts_front, box, thresh)
    assert "single_finger" in gestures
    assert ratio >= thresh.single_finger_min_ratio

    # Lip activity: silent mouth vs talking mouth oscillation
    lip_tracker = LipActivityTracker()
    for _ in range(6):
        act_quiet = lip_tracker.update("p_quiet", _synthetic_keypoints_for_box(box, mouth_open_ratio=0.04), thresh)
    assert act_quiet is not None and act_quiet.is_speaking is False

    for step in range(6):
        opening = 0.04 if step % 2 == 0 else 0.28
        act_talk = lip_tracker.update("p_talk", _synthetic_keypoints_for_box(box, mouth_open_ratio=opening), thresh)
    assert act_talk is not None and act_talk.is_speaking is True and act_talk.score > 0.5


def test_3d_hand_object_contact_rejects_background_cup_illusion() -> None:
    profile = StereoCameraProfile()
    box = Box(180, 60, 460, 460)
    kpts = _synthetic_keypoints_for_box(box)
    # Right wrist pixel coordinates
    wx, wy = float(kpts.body[10, 0]), float(kpts.body[10, 1])

    person = Person3D(
        person_id="person_1",
        body_track_id=1,
        body_box=box,
        confidence=0.95,
        keypoints=kpts,
        position_3d=Vec3(0.0, 0.0, 1.0),
    )
    # Depth map: person at 1.0m everywhere
    depth = np.full((480, 640), 1.0, dtype=np.float32)

    # Object 1: held cup right at wrist in 3D (Z=1.02m) -> ACCEPTED
    cup_held = Detection3D(
        label="cup",
        box=Box(wx - 20, wy - 20, wx + 20, wy + 20),
        confidence=0.9,
        position_3d=Vec3((wx - 320) * 1.02 / 620.0, (wy - 240) * 1.02 / 620.0, 1.02),
    )
    # Object 2: distant bottle overlapping exact same 2D wrist pixels, but Z=2.6m -> REJECTED!
    bottle_far = Detection3D(
        label="bottle",
        box=Box(wx - 20, wy - 20, wx + 20, wy + 20),
        confidence=0.9,
        position_3d=Vec3((wx - 320) * 2.6 / 620.0, (wy - 240) * 2.6 / 620.0, 2.6),
    )
    associate_held_objects_3d(
        [person],
        [cup_held, bottle_far],
        depth,
        profile,
        frame_width=640,
        frame_height=480,
        contact_threshold_m=0.18,
    )
    assert person.held_objects == ["cup"]
    assert cup_held.owner_person_id == "person_1"
    assert bottle_far.owner_person_id is None
