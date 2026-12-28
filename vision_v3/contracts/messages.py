"""Wire contracts between the robot, the brain and Vision V3.

Coordinates sent out are pixels of the analysed frame, origin top-left. V3 says who is where in the
picture; turning the head towards them is computed on the robot. ``distance_m`` is the depth from
the camera. Angles sent in (neck pose, sound direction): yaw positive = robot's left, pitch
positive = up.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class PixelBox(WireModel):
    x1: int
    y1: int
    x2: int
    y2: int


# =========================== IN 1: Embedded -> Vision ===========================


class StereoFrameMeta(WireModel):
    robot_id: str = Field(..., min_length=1)
    frame_id: int = Field(..., ge=0)
    device_ts_ms: int = Field(..., ge=0)
    layout: Literal["mono", "sxs"] = "mono"
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    neck_yaw_deg: float = 0.0
    neck_pitch_deg: float = 0.0
    head_moving: bool = False


FrameMeta = StereoFrameMeta


class EmbeddedTelemetry(WireModel):
    """High-frequency embedded sensor state: neck servo pose + mic-array DOA."""

    type: Literal["embedded.telemetry"] = "embedded.telemetry"
    robot_id: str = Field(..., min_length=1)
    device_ts_ms: int = Field(..., ge=0)
    neck_yaw_deg: float = 0.0
    neck_pitch_deg: float = 0.0
    head_moving: bool = False
    doa_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    doa_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    vad_active: bool = False
    speaking_energy: float | None = None


# ============================ IN 2: Brain -> Vision =============================


class AsrEvent(WireModel):
    """One user utterance from the brain. Every finished one makes V3 look once.

    ``speech_*_ago_ms`` say how long before sending the user started and stopped talking. They are
    durations, so the brain's clock need not match V3's.
    """

    type: Literal["asr.event"] = "asr.event"
    robot_id: str = Field(..., min_length=1)
    utterance_id: str = Field(..., min_length=1)
    text: str
    is_final: bool = True
    speech_started_ago_ms: int | None = Field(default=None, ge=0)
    speech_ended_ago_ms: int | None = Field(default=None, ge=0)
    ts_ms: int = Field(default=0, ge=0)
    speaker_name: str | None = None
    speaker_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    language: str = "zh"


class VisionDirective(WireModel):
    """What the brain asks V3 to do: whom to follow, what to look at, whose face to remember or forget."""

    type: Literal["vision.directive"] = "vision.directive"
    robot_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    action: Literal[
        "look_at", "release_gaze", "ask_vision", "cancel_directive", "remember_face", "forget_face", "list_faces"
    ]
    target_name: str | None = None  # whom to follow or forget, or what to call the face to be remembered
    target_person_id: str | None = None
    question: str | None = None
    fresh_frame: bool = False  # ask_vision: only use a frame captured after this request (head just turned)
    ttl_ms: int | None = Field(default=None, ge=200)
    ts_ms: int = Field(default=0, ge=0)


# ========================== OUT 1: Vision -> Embedded ===========================


class PersonInFrame(WireModel):
    person_id: str
    name: str | None = None
    label: str | None = None  # how descriptions refer to this person, e.g. "左边的人"
    identity_state: Literal["identified", "pending", "unknown", "no_face"] = "unknown"
    face_box: PixelBox | None = None  # None while the face is not visible, e.g. turned away
    body_box: PixelBox | None = None
    distance_m: float | None = None
    facing_robot: bool = False
    lip_speaking: bool = False
    is_waving: bool = False
    held_objects: list[str] = Field(default_factory=list)
    liveness_ok: bool = True  # False: a photo or a screen


class GazeTargetCommand(WireModel):
    """Per frame: who is in the picture, where, doing what, and which of them the robot is following.

    It is the state of that one frame. Whoever misses a message loses nothing that the next one lacks.
    """

    type: Literal["vision.gaze_target"] = "vision.gaze_target"
    schema_version: Literal[3] = 3
    robot_id: str
    frame_id: int
    ts_ms: int
    expires_at_ms: int
    mode: Literal["directive", "speaker", "wave", "glance", "ambient", "idle"]
    state: Literal["tracking", "waiting", "idle"]
    target_person_id: str | None = None
    target_name: str | None = None
    frame_width: int = 0
    frame_height: int = 0
    face_box: PixelBox | None = None
    body_box: PixelBox | None = None
    distance_m: float | None = None
    people: list[PersonInFrame] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    request_id: str | None = None

    def without_positions(self) -> GazeTargetCommand:
        nowhere = {"face_box": None, "body_box": None}
        return self.model_copy(update={**nowhere, "people": [p.model_copy(update=nowhere) for p in self.people]})


# =========================== OUT 2: Vision -> Brain =============================


class PersonSummary3D(WireModel):
    person_id: str
    name: str | None = None
    label: str | None = None  # how the description refers to this person, e.g. "左边的人"
    identity_state: Literal["identified", "pending", "unknown", "no_face"] = "unknown"
    distance_m: float | None = None
    depth_source: Literal["stereo", "mono_prior", "none"] = "none"
    facing_robot: bool = False
    lip_speaking: bool = False
    is_waving: bool = False
    liveness_ok: bool = True
    expression_hint: str | None = None
    gestures: list[str] = Field(default_factory=list)
    held_objects: list[str] = Field(default_factory=list)
    is_gaze_target: bool = False


class DeciderAnswerPayload(WireModel):
    name: str
    kind: Literal["predicate", "choice", "score"]
    probability: float | None = None
    choice: str | None = None
    score: float | None = None
    latency_ms: float = 0.0


class VisionFeedback(WireModel):
    """What one look saw: a description and emotions for the brain to put into its own words.

    With ``status="failed"`` there is no answer; ``scene_summary`` then only lists who is there.
    """

    type: Literal["vision.feedback"] = "vision.feedback"
    schema_version: Literal[3] = 3
    robot_id: str
    frame_id: int
    device_ts_ms: int
    generated_ts_ms: int
    trigger: Literal["asr", "scene_change", "directive", "heartbeat"]
    status: Literal["ok", "failed"] = "ok"
    error: Literal["no_frame", "timeout", "model_error", "bad_output"] | None = None
    utterance_id: str | None = None
    request_id: str | None = None
    active_speaker: PersonSummary3D | None = None
    addressed_to_robot: DeciderAnswerPayload | None = None
    deictic_target: DeciderAnswerPayload | None = None
    semantic_answer: str = ""
    scene_summary: str = ""
    emotion: str | None = None
    emotion_intensity: Literal["subtle", "moderate", "strong"] | None = None  # none for "neutral"
    person_emotions: dict[str, str] = Field(default_factory=dict)
    people: list[PersonSummary3D] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Export JSON Schemas for all 3-end contract models (for cross-team CI alignment)."""
    models = (
        StereoFrameMeta,
        EmbeddedTelemetry,
        AsrEvent,
        VisionDirective,
        GazeTargetCommand,
        VisionFeedback,
    )
    return {model.__name__: model.model_json_schema() for model in models}
