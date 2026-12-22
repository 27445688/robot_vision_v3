"""Minimal 2-in-2-out contracts decoupling Embedded, Brain (AnnieHarbor), and Vision Cloud.

Coordinate convention (Robot Base Frame):
- yaw_deg:   0 = straight ahead, positive = robot's LEFT, negative = robot's RIGHT.
- pitch_deg: 0 = level horizon, positive = UP, negative = DOWN.
- distance_m: metric depth Z in meters from camera optical center.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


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
    """Speech transcription event forwarded by Brain to condition attention & VLM."""

    type: Literal["asr.event"] = "asr.event"
    robot_id: str = Field(..., min_length=1)
    utterance_id: str = Field(..., min_length=1)
    text: str
    is_final: bool = True
    ts_ms: int = Field(..., ge=0)
    speaker_name: str | None = None
    speaker_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    language: str = "zh"


class VisionDirective(WireModel):
    """Explicit intent-level directive from Brain (look_at / release / ask_vision)."""

    type: Literal["vision.directive"] = "vision.directive"
    robot_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    action: Literal["look_at", "release_gaze", "ask_vision", "cancel_directive"]
    target_name: str | None = None
    target_person_id: str | None = None
    question: str | None = None
    ttl_ms: int | None = Field(default=None, ge=200)
    ts_ms: int = Field(..., ge=0)


# ========================== OUT 1: Vision -> Embedded ===========================


class GazeTargetCommand(WireModel):
    """High-frequency (15-30Hz) robot-body-frame gaze command for smooth servo control."""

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
    target_yaw_deg: float | None = None
    target_pitch_deg: float | None = None
    distance_m: float | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    request_id: str | None = None


# =========================== OUT 2: Vision -> Brain =============================


class PersonSummary3D(WireModel):
    person_id: str
    name: str | None = None
    identity_state: Literal["identified", "pending", "unknown", "no_face"] = "unknown"
    distance_m: float | None = None
    depth_source: Literal["stereo", "mono_prior", "none"] = "none"
    azimuth_deg: float | None = None
    elevation_deg: float | None = None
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
    """Event-driven & ASR-conditioned semantic feedback for Brain dialogue generation."""

    type: Literal["vision.feedback"] = "vision.feedback"
    schema_version: Literal[3] = 3
    robot_id: str
    frame_id: int
    device_ts_ms: int
    generated_ts_ms: int
    trigger: Literal["asr", "scene_change", "directive", "heartbeat"]
    utterance_id: str | None = None
    request_id: str | None = None
    active_speaker: PersonSummary3D | None = None
    addressed_to_robot: DeciderAnswerPayload | None = None
    deictic_target: DeciderAnswerPayload | None = None
    semantic_answer: str = ""
    scene_summary: str = ""
    emotion: str | None = None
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
