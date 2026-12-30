"""Single-stream RGB monocular geometry: biometric distance prior & 2D hand-object contact.

Replaces stereo depth cleanly when running on a standard monocular RGB camera (1280x720
default, resolution-adaptive across 480p/720p/1080p/4K and portrait frames) with zero extra
GPU models and < 0.1 ms host CPU overhead:
  1. ``estimate_person_distance_mono``: pinhole projection from RTMW-133 anatomical spans
     (outer eye corners -> face height -> shoulder width -> face bbox fallback) with yaw
     foreshortening correction and per-track EMA smoothing (``MonoDistanceSmoother``).
  2. ``associate_held_objects_mono``: RTMW 21-keypoint hand/wrist proximity normalized by
     shoulder width, filtering out non-holdable furniture classes and oversized background boxes.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from vision_v3.config import MonocularThresholds, StereoCameraProfile
from vision_v3.core.types import Box, Detection3D, Person3D
from vision_v3.perception.stereo import scaled_intrinsics

MAX_DISTANCE_M = 6.0  # whoever is further away is reported as this far

NON_HOLDABLE_OBJECT_LABELS: frozenset[str] = frozenset(
    {
        "dining table",
        "chair",
        "couch",
        "tv",
        "potted plant",
        "bed",
        "bench",
        "refrigerator",
        "oven",
        "sink",
        "toilet",
        "bicycle",
        "car",
        "suitcase",
    }
)


def _dist_px(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(math.hypot(float(p2[0] - p1[0]), float(p2[1] - p1[1])))


def _point_to_box_distance(px: float, py: float, box: Box) -> float:
    dx = max(box.x1 - px, 0.0, px - box.x2)
    dy = max(box.y1 - py, 0.0, py - box.y2)
    return float(math.hypot(dx, dy))


def estimate_person_distance_mono(
    person: Person3D,
    profile: StereoCameraProfile,
    *,
    frame_width: int,
    frame_height: int,
    thresholds: MonocularThresholds | None = None,
) -> float | None:
    """Estimate camera-to-person metric depth (meters) from RTMW-133 biometric priors.

    Somebody too small to be measured is far away. Only without any box is there no distance.
    """
    cfg = thresholds or MonocularThresholds()
    if not cfg.enabled:
        return None
    fx, fy, _cx, _cy = scaled_intrinsics(profile, frame_width=frame_width, frame_height=frame_height)
    yaw_deg = abs(person.head_pose.yaw_deg) if person.head_pose is not None else 0.0
    yaw_cos = max(0.50, math.cos(math.radians(min(60.0, yaw_deg))))
    is_profile = yaw_deg > 35.0

    box = person.body_box if person.body_box is not None and person.body_box.is_valid() else None
    z_box = fx * 0.42 / max(1.0, box.width) if box is not None else 0.0
    # A cue that puts somebody far away is right unless their body is much too large for that
    limit_m = max(MAX_DISTANCE_M, 3.0 * z_box)
    estimates: list[tuple[float, float]] = []  # (z_m, weight)

    if person.keypoints is not None:
        f68 = person.keypoints.face68
        body = person.keypoints.body

        # Cue 1: Outer eye-corner span (face68[36] to face68[45] ~ 9.5 cm), frontal/near-frontal only
        if f68[36, 2] >= 0.35 and f68[45, 2] >= 0.35 and yaw_deg <= 35.0:
            eye_px = _dist_px(f68[36, :2], f68[45, :2])
            if eye_px >= 6.0:
                z_eye = (fx * cfg.eye_outer_span_m * yaw_cos) / eye_px
                if 0.20 <= z_eye <= limit_m:
                    estimates.append((z_eye, 0.50))

        # Cue 2: Eyebrow midpoint (19, 24) to chin (8) vertical face height (~13.5 cm), yaw-invariant!
        if f68[8, 2] >= 0.35 and (f68[19, 2] >= 0.35 or f68[24, 2] >= 0.35):
            brow_pts = [f68[idx, :2] for idx in (19, 24) if f68[idx, 2] >= 0.35]
            brow_mid = np.mean(brow_pts, axis=0)
            face_h_px = _dist_px(brow_mid, f68[8, :2])
            if face_h_px >= 8.0:
                z_face_h = (fy * cfg.face_height_m) / face_h_px
                if 0.20 <= z_face_h <= limit_m:
                    estimates.append((z_face_h, 0.55 if is_profile else 0.35))

        # Cue 3: Shoulder span (body[5] to body[6] ~ 38 cm), yaw-compensated for side/seated profiles
        if body[5, 2] >= 0.35 and body[6, 2] >= 0.35:
            sh_px = _dist_px(body[5, :2], body[6, :2])
            if sh_px >= 14.0:
                z_sh = (fx * cfg.shoulder_width_m * yaw_cos) / sh_px
                if 0.25 <= z_sh <= limit_m:
                    estimates.append((z_sh, 0.14 if is_profile else 0.25))

    # Cue 4: Vertical face bounding-box height (~18.0 cm, yaw-invariant!) as strong profile/fallback cue
    if person.face is not None and person.face.box.is_valid():
        fh_px = person.face.box.height
        if fh_px >= 12.0:
            z_fh = (fy * 0.180) / fh_px
            if 0.20 <= z_fh <= limit_m and (not estimates or is_profile):
                estimates.append((z_fh, 0.35 if is_profile else 0.25))

    # Cue 5: Conservative seated/upper-body bbox width fallback when all face & shoulder landmarks are occluded
    if not estimates and box is not None:
        estimates.append((max(0.35, z_box * yaw_cos), 0.15))

    if not estimates:
        return None

    # Outlier rejection when >= 2 cues exist (drop cues > 1.75x away from median)
    if len(estimates) >= 2:
        med = float(np.median([z for z, _ in estimates]))
        filtered = [(z, w) for z, w in estimates if 0.55 * med <= z <= 1.75 * med]
        if filtered:
            estimates = filtered

    total_w = sum(w for _, w in estimates)
    z_est = sum(z * w for z, w in estimates) / max(total_w, 1e-6)
    return round(max(0.25, min(MAX_DISTANCE_M, float(z_est))), 3)


class MonoDistanceSmoother:
    """Per-track exponential moving average smoother for monocular distance estimates."""

    def __init__(self) -> None:
        self._state: dict[str, float] = {}

    def update(self, person_id: str, raw_z_m: float, *, alpha: float = 0.35) -> float:
        a = max(0.05, min(1.0, float(alpha)))
        prev = self._state.get(person_id)
        if prev is None:
            smoothed = float(raw_z_m)
        else:
            smoothed = prev * (1.0 - a) + float(raw_z_m) * a
        self._state[person_id] = smoothed
        return round(smoothed, 3)

    def prune(self, active_ids: set[str]) -> None:
        stale = [pid for pid in self._state if pid not in active_ids]
        for pid in stale:
            del self._state[pid]


def _hand_anchor_points(person: Person3D) -> list[tuple[float, float]]:
    """Collect high-confidence wrist, palm-center, and fingertip points from RTMW-133."""
    if person.keypoints is None:
        return []
    anchors: list[tuple[float, float]] = []
    body = person.keypoints.body
    for wrist_idx in (9, 10):
        if body[wrist_idx, 2] >= 0.35:
            anchors.append((float(body[wrist_idx, 0]), float(body[wrist_idx, 1])))
    for hand in (person.keypoints.left_hand, person.keypoints.right_hand):
        valid = hand[hand[:, 2] >= 0.35]
        if valid.shape[0] >= 4:
            # Palm / hand centroid + index/thumb/middle fingertips (4, 8, 12)
            anchors.append((float(valid[:, 0].mean()), float(valid[:, 1].mean())))
            for tip_idx in (4, 8, 12):
                if hand[tip_idx, 2] >= 0.35:
                    anchors.append((float(hand[tip_idx, 0]), float(hand[tip_idx, 1])))
    return anchors


def _person_scale_px(person: Person3D) -> float:
    if person.keypoints is not None:
        body = person.keypoints.body
        if body[5, 2] >= 0.35 and body[6, 2] >= 0.35:
            sh = _dist_px(body[5, :2], body[6, :2])
            if sh >= 16.0:
                return sh
    if person.body_box is not None and person.body_box.is_valid():
        return max(24.0, person.body_box.width * 0.55)
    return 80.0


class HeldObjectFilter:
    """Keeps only what was at the same person's hand several times within a second.

    In a flat picture, something on a desk behind an arm looks as if it were held. It is mostly found on
    a frame or two only, while something in a hand moves along with it and stays.
    """

    SIGHTINGS = 3
    WITHIN_MS = 1000

    def __init__(self) -> None:
        self._sightings: dict[tuple[str, str], deque[int]] = {}

    def update(self, people: list[Person3D], objects: list[Detection3D], now_ms: int) -> None:
        self._sightings = {
            key: seen for key, seen in self._sightings.items() if 0 <= now_ms - seen[-1] <= self.WITHIN_MS
        }
        for person in people:
            for label in list(person.held_objects):
                seen = self._sightings.setdefault((person.person_id, label), deque(maxlen=self.SIGHTINGS))
                seen.append(now_ms)
                if len(seen) < self.SIGHTINGS or now_ms - seen[0] > self.WITHIN_MS:
                    person.held_objects.remove(label)
                    for obj in objects:
                        if obj.label == label and obj.owner_person_id == person.person_id:
                            obj.owner_person_id = None


def associate_held_objects_mono(
    people: list[Person3D],
    objects: list[Detection3D],
    *,
    thresholds: MonocularThresholds | None = None,
) -> None:
    """Associate holdable desktop objects to people in mono RGB using RTMW hand proximity."""
    if not people or not objects:
        return
    cfg = thresholds or MonocularThresholds()

    person_anchors: list[tuple[Person3D, list[tuple[float, float]], float]] = [
        (p, _hand_anchor_points(p), _person_scale_px(p)) for p in people
    ]

    for obj in objects:
        if obj.label.strip().lower() in NON_HOLDABLE_OBJECT_LABELS:
            continue
        if not obj.box.is_valid():
            continue
        best_person: Person3D | None = None
        best_norm_dist = cfg.hand_object_contact_ratio
        for person, anchors, scale_px in person_anchors:
            if not anchors:
                continue
            if person.body_box is not None and person.body_box.is_valid():
                if obj.box.area > person.body_box.area * cfg.max_held_object_body_area_ratio:
                    continue
            min_px = min(_point_to_box_distance(ax, ay, obj.box) for ax, ay in anchors)
            norm_d = min_px / max(scale_px, 16.0)
            if norm_d <= best_norm_dist:
                best_norm_dist = norm_d
                best_person = person
        if best_person is not None:
            obj.owner_person_id = best_person.person_id
            if obj.label not in best_person.held_objects:
                best_person.held_objects.append(obj.label)
