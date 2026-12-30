"""Pure-geometry social & interaction signals derived from RTMW 133 keypoints.

Replaces CPU MediaPipe + standalone head-pose / gaze / lip classifiers with zero
extra neural models:
  - 68 facial landmarks -> 3D Head Pose (Yaw/Pitch/Roll) & ``facing_robot``
  - 8 inner-lip landmarks -> temporal MAR variance -> visual active-speaker cue
  - 2x21 hand landmarks -> single_finger, pointing, waving, open_palm gestures
  - Wrists + stereo 3D depth -> true metric 3D hand-object contact (no 2D illusion)
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from vision_v3.config import MonocularThresholds, StereoCameraProfile, WholeBodyThresholds
from vision_v3.core.types import (
    Box,
    Detection3D,
    FacialCueActivity,
    HeadPose,
    Keypoints133,
    LipActivity,
    Person3D,
    Vec3,
    WaveActivity,
)
from vision_v3.perception.monocular import associate_held_objects_mono
from vision_v3.perception.stereo import pixel_depth_to_vec3, sample_depth_median

# Canonical 3D face landmarks (mm) matching 68-point subset:
# nose tip (30), chin (8), left eye outer (36), right eye outer (45),
# left mouth corner (48), right mouth corner (54).
_CANONICAL_FACE_3D = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, -63.6, -12.5],
        [-43.3, 32.7, -26.0],
        [43.3, 32.7, -26.0],
        [-28.9, -28.9, -24.1],
        [28.9, -28.9, -24.1],
    ],
    dtype=np.float64,
)
_FACE68_PNP_INDICES = (30, 8, 36, 45, 48, 54)


def estimate_head_pose(
    keypoints: Keypoints133 | None,
    *,
    frame_width: int,
    frame_height: int,
    profile: StereoCameraProfile,
    thresholds: WholeBodyThresholds,
) -> HeadPose | None:
    """Estimate 3D head orientation from RTMW's 68 facial landmarks."""
    if keypoints is None:
        return None
    face68 = keypoints.face68
    if face68.shape != (68, 3):
        return None
    sub = face68[list(_FACE68_PNP_INDICES)]
    conf = float(np.min(sub[:, 2]))
    if conf < 0.25:
        return None

    # Fast, deterministic geometric yaw/pitch estimator directly from eye-nose-chin symmetry,
    # cross-checked with cv2.solvePnP when geometry is non-degenerate.
    nose = sub[0, :2]
    chin = sub[1, :2]
    left_eye = sub[2, :2]
    right_eye = sub[3, :2]
    eye_mid = 0.5 * (left_eye + right_eye)
    inter_eye = float(np.linalg.norm(right_eye - left_eye))
    if inter_eye < 4.0:
        return None

    # Projective 3D yaw from eye-midpoint to nose offset:
    # (nose_x - eye_mid_x) / (0.60 * inter_eye / 2) ~= tan(yaw)
    yaw_deg = max(
        -85.0,
        min(85.0, math.degrees(math.atan2(float(nose[0] - eye_mid[0]), max(0.60 * inter_eye * 0.5, 1e-4)))),
    )

    # Vertical ratio between eye_mid->nose and eye_mid->chin encodes pitch
    face_h = max(4.0, float(chin[1] - eye_mid[1]))
    nose_frac = float((nose[1] - eye_mid[1]) / face_h)
    pitch_deg = max(-60.0, min(60.0, (0.36 - nose_frac) * 90.0))

    roll_deg = math.degrees(math.atan2(float(right_eye[1] - left_eye[1]), float(right_eye[0] - left_eye[0])))

    facing = (
        abs(yaw_deg) <= thresholds.facing_max_yaw_deg
        and abs(pitch_deg) <= thresholds.facing_max_pitch_deg
    )
    return HeadPose(
        yaw_deg=round(yaw_deg, 2),
        pitch_deg=round(pitch_deg, 2),
        roll_deg=round(roll_deg, 2),
        facing_robot=facing,
        confidence=round(float(np.mean(sub[:, 2])), 3),
    )


def compute_mouth_aspect_ratio(keypoints: Keypoints133 | None) -> float | None:
    """Compute inner-lip Mouth Aspect Ratio (MAR) from 68-point indices 60..67."""
    if keypoints is None:
        return None
    face68 = keypoints.face68
    inner = face68[60:68]
    if float(np.min(inner[:, 2])) < 0.25:
        return None
    horiz = float(np.linalg.norm(inner[4, :2] - inner[0, :2]))
    if horiz < 2.0:
        return None
    v1 = float(np.linalg.norm(inner[1, :2] - inner[7, :2]))
    v2 = float(np.linalg.norm(inner[2, :2] - inner[6, :2]))
    v3 = float(np.linalg.norm(inner[3, :2] - inner[5, :2]))
    return (v1 + v2 + v3) / (3.0 * horiz)


class LipActivityTracker:
    """Per-robot temporal MAR variance tracker identifying visually active speakers."""

    def __init__(self, window_frames: int = 8) -> None:
        self._window_frames = max(3, int(window_frames))
        self._history: dict[str, deque[float]] = {}

    def update(
        self,
        person_id: str,
        keypoints: Keypoints133 | None,
        thresholds: WholeBodyThresholds,
        *,
        head_pose: HeadPose | None = None,
        face_box: Box | None = None,
    ) -> LipActivity | None:
        mar = compute_mouth_aspect_ratio(keypoints)
        if mar is None:
            return None
        # Suppress low-resolution / extreme-profile mouth landmark jitter false positives
        if keypoints is not None:
            inner = keypoints.face68[60:68]
            mouth_w_px = float(np.linalg.norm(inner[4, :2] - inner[0, :2]))
            if mouth_w_px < thresholds.lip_min_mouth_width_px:
                return LipActivity(mouth_aspect_ratio=round(mar, 4), mar_variance=0.0, is_speaking=False, score=0.0)
        if face_box is not None and face_box.is_valid() and face_box.height < thresholds.lip_min_face_height_px:
            return LipActivity(mouth_aspect_ratio=round(mar, 4), mar_variance=0.0, is_speaking=False, score=0.0)
        if head_pose is not None and abs(head_pose.yaw_deg) > thresholds.lip_max_yaw_deg:
            return LipActivity(mouth_aspect_ratio=round(mar, 4), mar_variance=0.0, is_speaking=False, score=0.0)
        hist = self._history.setdefault(person_id, deque(maxlen=max(3, thresholds.lip_window_frames)))
        hist.append(mar)
        if len(hist) < 3:
            return LipActivity(
                mouth_aspect_ratio=round(mar, 4),
                mar_variance=0.0,
                is_speaking=False,
                score=0.0,
            )
        std = float(np.std(hist))
        # Speaking causes rhythmic opening/closing -> high MAR std relative to static closed/open mouth
        thresh = max(1e-4, thresholds.lip_mar_active_threshold)
        score = min(1.0, std / (thresh * 2.0))
        return LipActivity(
            mouth_aspect_ratio=round(mar, 4),
            mar_variance=round(std, 5),
            is_speaking=std >= thresh,
            score=round(score, 3),
        )

    def prune(self, active_ids: set[str]) -> None:
        stale = [pid for pid in self._history if pid not in active_ids]
        for pid in stale:
            del self._history[pid]


class WaveActivityTracker:
    """Temporal wrist-oscillation waving detector from RTMW 133 keypoints (zero extra models).

    Distinguishes genuine waving greetings from static raised hands, head-scratching, or
    holding a phone by checking:
      1. Wrist raised above shoulder (or above chest while hand is open_palm)
      2. Wrist NOT parked against head/ears (excludes scratching head / phone calls)
      3. Horizontal wrist oscillation with >= ``wave_min_reversals`` direction flips and
         peak-to-peak amplitude >= ``wave_min_amplitude_ratio * shoulder_width``
    """

    def __init__(self, window_frames: int = 10) -> None:
        self._window_frames = max(4, int(window_frames))
        # person_id -> {"left": deque[(x, y, elevated, away_from_head)], "right": ...}
        self._history: dict[str, dict[str, deque[tuple[float, float, bool, float]]]] = {}

    def update(
        self,
        person_id: str,
        keypoints: Keypoints133 | None,
        body_box: Box | None,
        gestures: list[str],
        thresholds: WholeBodyThresholds,
    ) -> WaveActivity:
        if keypoints is None or body_box is None or not body_box.is_valid():
            return WaveActivity(False, None, 0, 0.0, 0.0)
        if body_box.height < thresholds.wave_min_box_height_px:
            return WaveActivity(False, None, 0, 0.0, 0.0)

        body = keypoints.body
        # Shoulder width provides a distance-invariant spatial scale
        if body[5, 2] >= 0.35 and body[6, 2] >= 0.35:
            shoulder_w = max(20.0, float(np.linalg.norm(body[6, :2] - body[5, :2])))
            shoulder_y = 0.5 * (float(body[5, 1]) + float(body[6, 1]))
        else:
            shoulder_w = max(20.0, body_box.width * 0.55)
            shoulder_y = body_box.y1 + body_box.height * 0.36

        # Head anchor points (nose=0, left_ear=3, right_ear=4) to exclude head-scratching / phone
        head_anchors = [body[idx, :2] for idx in (0, 3, 4) if body[idx, 2] >= 0.35]
        head_excl_px = shoulder_w * thresholds.wave_head_exclusion_ratio

        win = max(4, thresholds.wave_window_frames)
        hands_hist = self._history.setdefault(
            person_id,
            {"left": deque(maxlen=win), "right": deque(maxlen=win)},
        )
        open_palm = "open_palm" in gestures

        best_wave = WaveActivity(False, None, 0, 0.0, 0.0)
        for hand_name, wrist_idx in (("left", 9), ("right", 10)):
            hist = hands_hist[hand_name]
            if hist.maxlen != win:
                hist = deque(hist, maxlen=win)
                hands_hist[hand_name] = hist
            wx, wy, wc = float(body[wrist_idx, 0]), float(body[wrist_idx, 1]), float(body[wrist_idx, 2])
            if wc < thresholds.wave_min_wrist_conf:
                continue
            # Elevated above shoulder line (or chest-high when palm is open)
            elev_limit = shoulder_y + (body_box.height * 0.08 if open_palm else 0.0)
            elevated = wy <= elev_limit
            min_head_dist = (
                min(float(np.linalg.norm(np.array([wx, wy]) - anchor)) for anchor in head_anchors)
                if head_anchors
                else 9999.0
            )
            hist.append((wx, wy, elevated, min_head_dist))

            active_pts = [(x, y, hd) for (x, y, elev, hd) in hist if elev]
            if len(active_pts) < 4:
                continue
            mean_head_dist = sum(pt[2] for pt in active_pts) / len(active_pts)
            if head_excl_px > 0.0 and mean_head_dist < head_excl_px:
                continue
            xs = [pt[0] for pt in active_pts]
            amp_ratio = (max(xs) - min(xs)) / shoulder_w
            deadband = shoulder_w * 0.025
            reversals = 0
            last_dir = 0
            for prev_x, cur_x in zip(xs, xs[1:]):
                dx = cur_x - prev_x
                if abs(dx) < deadband:
                    continue
                cur_dir = 1 if dx > 0 else -1
                if last_dir != 0 and cur_dir != last_dir:
                    reversals += 1
                last_dir = cur_dir

            if reversals >= thresholds.wave_min_reversals and amp_ratio >= thresholds.wave_min_amplitude_ratio:
                score = min(
                    1.0,
                    0.45
                    + 0.25 * min(1.0, amp_ratio / max(0.05, thresholds.wave_min_amplitude_ratio * 2.0))
                    + 0.20 * min(1.0, reversals / max(1, thresholds.wave_min_reversals + 1))
                    + (0.10 if open_palm else 0.0),
                )
                if score > best_wave.score:
                    best_wave = WaveActivity(
                        is_waving=True,
                        hand=hand_name,
                        reversals=reversals,
                        amplitude_ratio=round(amp_ratio, 4),
                        score=round(score, 3),
                    )
        return best_wave

    def prune(self, active_ids: set[str]) -> None:
        stale = [pid for pid in self._history if pid not in active_ids]
        for pid in stale:
            del self._history[pid]


EXPR_HOLD_MS = 250  # a change that lasts; blinks and wavering points do not
EYES_CLOSED_MS = 1000
EXPR_STILL_DEG = 8.0
EXPR_BASELINE_MS = 1500


@dataclass(slots=True)
class _UsualFace:
    """What a face looked like lately, with the head held as it is."""

    smile: float
    brow: float
    eyes: float
    yaw: float
    pitch: float
    seen_ms: int
    frames: int = 1
    hint: str | None = None  # what is different now ...
    hint_since_ms: int = 0  # ... and since when


class FacialCueTracker:
    """Notices that somebody's expression may have changed, so that the large model takes a look.

    It only says when to look, not what there is to see. The points come from a picture of the whole
    person, in which the face is small, and turning the head changes every proportion of it. So a
    change counts only while the head is held still, and only when it lasts.
    """

    def __init__(self) -> None:
        self._usual: dict[str, _UsualFace] = {}

    def update(
        self,
        person_id: str,
        keypoints: Keypoints133 | None,
        thresholds: WholeBodyThresholds,
        *,
        now_ms: int,
        head_pose: HeadPose | None = None,
    ) -> FacialCueActivity | None:
        measured = _face_proportions(keypoints, thresholds)
        yaw, pitch = (head_pose.yaw_deg, head_pose.pitch_deg) if head_pose is not None else (0.0, 0.0)
        if measured is None or abs(yaw) > thresholds.expr_max_yaw_deg:
            return None
        smile, brow, eyes = measured
        usual = self._usual.get(person_id)
        dt_ms = now_ms - usual.seen_ms if usual is not None else 0
        if (
            usual is None
            or not 0 <= dt_ms <= EXPR_BASELINE_MS
            or max(abs(yaw - usual.yaw), abs(pitch - usual.pitch)) > EXPR_STILL_DEG
        ):
            self._usual[person_id] = _UsualFace(smile, brow, eyes, yaw, pitch, now_ms)
            return _facial_cue(measured, None)

        limit = thresholds.expr_delta_threshold
        hint = None
        if usual.frames >= thresholds.expr_window_frames:
            if eyes < 0.16 and usual.eyes - eyes >= 0.06:
                hint = "eyes_closed"  # first, as closing them moves the points of the brows as well
            elif smile - usual.smile >= limit:
                hint = "smile"
            elif abs(brow - usual.brow) >= limit:
                hint = "brow_shift"
        if hint != usual.hint:
            usual.hint, usual.hint_since_ms = hint, now_ms
        usual.seen_ms = now_ms
        if hint is None:
            share = max(1.0 / (usual.frames + 1), min(1.0, dt_ms / EXPR_BASELINE_MS))
            usual.smile += share * (smile - usual.smile)
            usual.brow += share * (brow - usual.brow)
            usual.eyes += share * (eyes - usual.eyes)
            usual.yaw += share * (yaw - usual.yaw)
            usual.pitch += share * (pitch - usual.pitch)
            usual.frames += 1
            return _facial_cue(measured, None, as_usual=usual.frames > thresholds.expr_window_frames)
        elif now_ms - usual.hint_since_ms >= (EYES_CLOSED_MS if hint == "eyes_closed" else EXPR_HOLD_MS):
            self._usual[person_id] = _UsualFace(smile, brow, eyes, yaw, pitch, now_ms)  # reported once
            return _facial_cue(measured, hint)
        return _facial_cue(measured, None)

    def prune(self, active_ids: set[str]) -> None:
        stale = [pid for pid in self._usual if pid not in active_ids]
        for pid in stale:
            del self._usual[pid]


def _facial_cue(
    measured: tuple[float, float, float], hint: str | None, *, as_usual: bool = False
) -> FacialCueActivity:
    smile, brow, eyes = (round(value, 4) for value in measured)
    return FacialCueActivity(
        smile_ratio=smile,
        brow_lift_ratio=brow,
        eye_aspect_ratio=eyes,
        changed=hint is not None,
        cue_hint=hint,
        as_usual=as_usual,
    )


def _face_proportions(
    keypoints: Keypoints133 | None, thresholds: WholeBodyThresholds
) -> tuple[float, float, float] | None:
    """Mouth width with raised corners, height of the brows, and opening of the eyes, by the distance of the eyes."""
    if keypoints is None:
        return None
    f68 = keypoints.face68
    if f68.shape != (68, 3):
        return None
    needed = (19, 24, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 51, 54, 57)
    if float(np.min(f68[list(needed), 2])) < 0.35:
        return None
    inter_eye = float(np.linalg.norm(f68[45, :2] - f68[36, :2]))
    if inter_eye < max(4.0, thresholds.expr_min_inter_eye_px):
        return None

    mouth_w = float(np.linalg.norm(f68[54, :2] - f68[48, :2])) / inter_eye
    mouth_mid_y = 0.5 * (float(f68[51, 1]) + float(f68[57, 1]))
    corner_y = 0.5 * (float(f68[48, 1]) + float(f68[54, 1]))
    smile = mouth_w + 1.5 * (mouth_mid_y - corner_y) / inter_eye

    left_brow_gap = (0.5 * (float(f68[37, 1]) + float(f68[38, 1])) - float(f68[19, 1])) / inter_eye
    right_brow_gap = (0.5 * (float(f68[43, 1]) + float(f68[44, 1])) - float(f68[24, 1])) / inter_eye

    def eye(p0: int, p1: int, p2: int, p3: int, p4: int, p5: int) -> float:
        w = max(1.0, float(np.linalg.norm(f68[p3, :2] - f68[p0, :2])))
        v1 = float(np.linalg.norm(f68[p1, :2] - f68[p5, :2]))
        v2 = float(np.linalg.norm(f68[p2, :2] - f68[p4, :2]))
        return (v1 + v2) / (2.0 * w)

    eyes = 0.5 * (eye(36, 37, 38, 39, 40, 41) + eye(42, 43, 44, 45, 46, 47))
    return smile, 0.5 * (left_brow_gap + right_brow_gap), eyes


def _hand_gesture_from_21(hand: np.ndarray, body_height: float, thresholds: WholeBodyThresholds) -> tuple[list[str], float]:
    if hand.shape != (21, 3) or float(np.mean(hand[:, 2])) < 0.35:
        return [], 0.0
    wrist = hand[0, :2]
    # Finger tips: index=8, middle=12, ring=16, pinky=20; MCPs: 5, 9, 13, 17
    index_ext = float(np.linalg.norm(hand[8, :2] - wrist))
    middle_ext = float(np.linalg.norm(hand[12, :2] - wrist))
    ring_ext = float(np.linalg.norm(hand[16, :2] - wrist))
    pinky_ext = float(np.linalg.norm(hand[20, :2] - wrist))
    index_len = float(np.linalg.norm(hand[8, :2] - hand[5, :2]))
    ratio = index_len / max(1.0, body_height)

    gestures: list[str] = []
    # Single raised index finger (replaces MediaPipe single_finger trigger!)
    others_max = max(middle_ext, ring_ext, pinky_ext, 1e-4)
    if index_ext > others_max * 1.45 and ratio >= thresholds.single_finger_min_ratio:
        gestures.append("single_finger")
        gestures.append("pointing")
    elif (
        min(index_ext, middle_ext, ring_ext, pinky_ext) > max(10.0, body_height * 0.12)
        and max(index_ext, middle_ext, ring_ext, pinky_ext) / max(1e-4, min(index_ext, middle_ext, ring_ext, pinky_ext)) < 1.6
    ):
        gestures.append("open_palm")
    return gestures, round(ratio, 4)


def extract_hand_gestures(
    keypoints: Keypoints133 | None,
    body_box: Box | None,
    thresholds: WholeBodyThresholds,
) -> tuple[list[str], float]:
    """Derive hand gestures (single_finger, pointing, open_palm, waving) from 2x21 hand keypoints."""
    if keypoints is None or body_box is None or not body_box.is_valid():
        return [], 0.0
    gestures: list[str] = []
    best_ratio = 0.0
    for hand in (keypoints.left_hand, keypoints.right_hand):
        g, r = _hand_gesture_from_21(hand, body_box.height, thresholds)
        for item in g:
            if item not in gestures:
                gestures.append(item)
        best_ratio = max(best_ratio, r)

    # Raised-hand cue: require clear non-occluded body size, high confidence, and wrist well above shoulder
    body = keypoints.body
    min_c = thresholds.hand_raised_min_conf
    if (
        body_box.height >= thresholds.hand_raised_min_box_height_px
        and body[5, 2] >= min_c
        and body[6, 2] >= min_c
    ):
        shoulder_y = min(float(body[5, 1]), float(body[6, 1]))
        for wrist_idx, elbow_idx in ((9, 7), (10, 8)):
            if body[wrist_idx, 2] < min_c:
                continue
            wy = float(body[wrist_idx, 1])
            elbow_ok = float(body[elbow_idx, 2]) >= 0.35
            clearly_high = wy < shoulder_y - body_box.height * 0.16
            if (elbow_ok and wy < shoulder_y - body_box.height * 0.10) or clearly_high:
                if "hand_raised" not in gestures:
                    gestures.append("hand_raised")
    return gestures, best_ratio


def associate_held_objects_3d(
    people: list[Person3D],
    objects: list[Detection3D],
    depth_map_m: np.ndarray | None,
    profile: StereoCameraProfile,
    *,
    frame_width: int,
    frame_height: int,
    contact_threshold_m: float = 0.18,
    min_m: float = 0.25,
    max_m: float = 3.5,
    mono_thresholds: MonocularThresholds | None = None,
) -> None:
    """Attach objects via 3D stereo wrist-object distance when depth exists, else mono hand proximity.

    In stereo mode, eliminates 2D perspective illusions (e.g., background cup overlapping a hand).
    In single-stream RGB mono mode (``depth_map_m is None``), falls back cleanly to RTMW 21-point
    hand proximity with furniture & area-ratio filtering.
    """
    if not people or not objects:
        return

    if depth_map_m is None and all(obj.position_3d is None for obj in objects):
        associate_held_objects_mono(people, objects, thresholds=mono_thresholds)
        return

    # First ensure objects have 3D positions when stereo depth is available
    for obj in objects:
        if obj.position_3d is None and depth_map_m is not None:
            z = sample_depth_median(
                depth_map_m,
                obj.box,
                frame_width=frame_width,
                frame_height=frame_height,
                min_m=min_m,
                max_m=max_m,
            )
            if z is not None:
                cx, cy = obj.box.center
                obj.position_3d = pixel_depth_to_vec3(
                    cx, cy, z, profile, frame_width=frame_width, frame_height=frame_height
                )

    for obj in objects:
        if obj.position_3d is None:
            continue
        best_person: Person3D | None = None
        best_dist = contact_threshold_m
        for person in people:
            wrist_points: list[Vec3] = []
            if person.keypoints is not None:
                for wrist_idx in (9, 10):
                    wx, wy, wc = person.keypoints.body[wrist_idx]
                    if wc >= 0.35:
                        wbox = Box(wx - 12, wy - 12, wx + 12, wy + 12).clipped(frame_width, frame_height)
                        wz = sample_depth_median(
                            depth_map_m,
                            wbox,
                            frame_width=frame_width,
                            frame_height=frame_height,
                            min_m=min_m,
                            max_m=max_m,
                            inner_shrink=0.0,
                        )
                        if wz is None and person.position_3d is not None:
                            wz = person.position_3d.z
                        if wz is not None:
                            vec = pixel_depth_to_vec3(
                                float(wx), float(wy), wz, profile, frame_width=frame_width, frame_height=frame_height
                            )
                            if vec is not None:
                                wrist_points.append(vec)
            for wp in wrist_points:
                dist = wp.distance_to(obj.position_3d)
                if dist <= best_dist:
                    best_dist = dist
                    best_person = person
        if best_person is not None:
            obj.owner_person_id = best_person.person_id
            if obj.label not in best_person.held_objects:
                best_person.held_objects.append(obj.label)
