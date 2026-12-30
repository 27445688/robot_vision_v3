"""Unified 2D/3D value types shared across every V3 module (zero circular deps)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True, slots=True)
class Box:
    """2D bounding box in left-eye (reference) source pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_xyxy(cls, values: Iterable[Any]) -> "Box":
        x1, y1, x2, y2 = (float(v) for v in list(values)[:4])
        return cls(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5

    def is_valid(self) -> bool:
        return (
            all(math.isfinite(v) for v in (self.x1, self.y1, self.x2, self.y2))
            and self.x2 > self.x1
            and self.y2 > self.y1
        )

    def scaled(self, sx: float, sy: float) -> "Box":
        return Box(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)

    def translated(self, dx: float, dy: float) -> "Box":
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def clipped(self, width: int, height: int) -> "Box":
        return Box(
            min(max(self.x1, 0.0), float(width)),
            min(max(self.y1, 0.0), float(height)),
            min(max(self.x2, 0.0), float(width)),
            min(max(self.y2, 0.0), float(height)),
        )

    def to_int(self) -> dict[str, int]:
        return {
            "x1": int(round(self.x1)),
            "y1": int(round(self.y1)),
            "x2": int(round(self.x2)),
            "y2": int(round(self.y2)),
        }

    def int_area(self) -> int:
        b = self.to_int()
        return max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])

    def normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        w, h = max(1, width), max(1, height)
        return (
            min(1.0, max(0.0, self.x1 / w)),
            min(1.0, max(0.0, self.y1 / h)),
            min(1.0, max(0.0, self.x2 / w)),
            min(1.0, max(0.0, self.y2 / h)),
        )

    def intersection(self, other: "Box") -> float:
        return max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1)) * max(
            0.0, min(self.y2, other.y2) - max(self.y1, other.y1)
        )

    def iou(self, other: "Box") -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class Vec3:
    """Metric 3D point in camera optical frame (meters): +X right, +Y down, +Z forward."""

    x: float
    y: float
    z: float

    def distance_to(self, other: "Vec3") -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )

    @property
    def norm(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @property
    def camera_azimuth_deg(self) -> float:
        """Horizontal angle in degrees (+left, -right) to match robot base yaw convention."""
        if self.z <= 1e-6:
            return 0.0
        return math.degrees(math.atan2(-self.x, self.z))

    @property
    def camera_elevation_deg(self) -> float:
        """Vertical angle in degrees (+up, -down) to match robot neck pitch convention."""
        if self.z <= 1e-6:
            return 0.0
        return math.degrees(math.atan2(-self.y, math.hypot(self.x, self.z)))


@dataclass(frozen=True, slots=True)
class StereoFrame:
    """One synchronized frame from a robot (either SxS stereo or mono fallback)."""

    robot_id: str
    frame_id: int
    device_ts_ms: int
    received_ts_ms: int
    left_bgr: np.ndarray
    right_bgr: np.ndarray | None = None
    neck_yaw_deg: float = 0.0
    neck_pitch_deg: float = 0.0
    head_moving: bool = False
    changed: bool = True

    @property
    def width(self) -> int:
        return int(self.left_bgr.shape[1])

    @property
    def height(self) -> int:
        return int(self.left_bgr.shape[0])

    @property
    def is_stereo(self) -> bool:
        return self.right_bgr is not None


@dataclass(frozen=True, slots=True)
class Keypoints133:
    """COCO-WholeBody 133-keypoint layout: (133, 3) float32 [x, y, score].

    Index ranges:
      0..16   : body (17)
      17..22  : feet (6)
      23..90  : face (68; mouth outer 71..82, inner 83..90)
      91..111 : left hand (21)
      112..132: right hand (21)
    """

    points: np.ndarray  # shape (133, 3)

    @property
    def body(self) -> np.ndarray:
        return self.points[0:17]

    @property
    def face68(self) -> np.ndarray:
        return self.points[23:91]

    @property
    def left_hand(self) -> np.ndarray:
        return self.points[91:112]

    @property
    def right_hand(self) -> np.ndarray:
        return self.points[112:133]


@dataclass(frozen=True, slots=True)
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    facing_robot: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class LipActivity:
    mouth_aspect_ratio: float
    mar_variance: float
    is_speaking: bool
    score: float


@dataclass(frozen=True, slots=True)
class WaveActivity:
    is_waving: bool
    hand: str | None  # "left" | "right" | None
    reversals: int
    amplitude_ratio: float
    score: float


@dataclass(frozen=True, slots=True)
class FacialCueActivity:
    smile_ratio: float
    brow_lift_ratio: float
    eye_aspect_ratio: float
    changed: bool
    cue_hint: str | None  # "smile" | "brow_shift" | "eyes_closed" | None
    as_usual: bool = False  # the face looks as it did for a while


@dataclass(slots=True)
class FaceObservation:
    box: Box
    confidence: float
    embedding: np.ndarray | None = None
    landmarks5: np.ndarray | None = None
    track_id: int | None = None
    name: str | None = None
    identity_state: str = "unknown"  # identified | pending | unknown
    identity_confidence: float | None = None
    liveness_depth_std_m: float | None = None
    liveness_ok: bool = True


@dataclass(slots=True)
class Detection3D:
    label: str
    box: Box
    confidence: float
    track_id: int | None = None
    position_3d: Vec3 | None = None
    owner_person_id: str | None = None


@dataclass(slots=True)
class Person3D:
    """Unified 3D representation of one person in a single frame."""

    person_id: str
    body_track_id: int | None
    body_box: Box | None
    confidence: float
    face: FaceObservation | None = None
    face_box: Box | None = None  # where the face is in this very frame; None while it cannot be seen
    keypoints: Keypoints133 | None = None
    reid_embedding: np.ndarray | None = None
    position_3d: Vec3 | None = None
    depth_source: str = "none"  # stereo | mono_prior | none
    body_azimuth_deg: float | None = None
    body_elevation_deg: float | None = None
    velocity_px_per_s: tuple[float, float] = (0.0, 0.0)
    motion_state: str = "stationary"  # stationary | moving_left | moving_right | unknown while the head turns
    head_pose: HeadPose | None = None
    lip_activity: LipActivity | None = None
    wave_activity: WaveActivity | None = None
    facial_cue: FacialCueActivity | None = None
    usual_face: np.ndarray | None = None  # what the face looked like just before its expression changed
    gestures: list[str] = field(default_factory=list)
    finger_length_ratio: float = 0.0
    held_objects: list[str] = field(default_factory=list)
    name: str | None = None
    identity_state: str = "no_face"  # identified | pending | unknown | no_face
    identity_confidence: float | None = None

    @property
    def distance_m(self) -> float | None:
        return None if self.position_3d is None else self.position_3d.z

    @property
    def facing_robot(self) -> bool:
        return bool(self.head_pose and self.head_pose.facing_robot)

    @property
    def lip_speaking(self) -> bool:
        return bool(self.lip_activity and self.lip_activity.is_speaking)

    @property
    def is_waving(self) -> bool:
        return bool(self.wave_activity and self.wave_activity.is_waving) or ("waving" in self.gestures)

    @property
    def expression_changed(self) -> bool:
        return bool(self.facial_cue and self.facial_cue.changed)

    @property
    def liveness_ok(self) -> bool:
        return True if self.face is None else self.face.liveness_ok


@dataclass(slots=True)
class WorldSnapshot:
    """Single-frame ground truth shared by Attention, Semantic VLM, and v2 Compat."""

    robot_id: str
    frame: StereoFrame
    people: list[Person3D] = field(default_factory=list)
    objects: list[Detection3D] = field(default_factory=list)
    depth_map_m: np.ndarray | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    arrived_ms: int = 0  # when V3 received the frame, on the session's own clock
    sharpness: float = 0.0  # higher means less blur; only comparable between frames of one camera
    attention: Any = None  # the AttentionDecision made on this frame

    def pixel_box(self, box: Box | None) -> dict[str, int] | None:
        """``box`` cut to the frame, in the whole pixels that are sent to other systems."""
        clipped = box.clipped(self.frame.width, self.frame.height) if box is not None else None
        return clipped.to_int() if clipped is not None and clipped.is_valid() else None

    def find_person(self, person_id: str) -> Person3D | None:
        return next((p for p in self.people if p.person_id == person_id), None)

    def find_by_name(self, name: str) -> Person3D | None:
        target = name.strip().lower()
        return next(
            (
                p
                for p in self.people
                if p.name and p.identity_state == "identified" and p.name.strip().lower() == target
            ),
            None,
        )
