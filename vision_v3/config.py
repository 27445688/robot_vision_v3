"""Strict Pydantic v2 configuration models with hot-reloadable host calibration."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServiceConfig(StrictModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8780, ge=1, le=65535)
    max_concurrent_robots: int = Field(default=32, ge=1, le=512)
    session_idle_timeout_s: float = Field(default=300.0, gt=0.0)
    clock_log_path: str | None = "runtime_state/clock_metrics.jsonl"
    clock_log_max_mb: int = Field(default=500, ge=1)  # the oldest lines are dropped beyond that
    auth_token_env: str | None = "VISION_V3_API_TOKEN"


class DetPosePoolConfig(StrictModel):
    backend: Literal["fake", "tensorrt", "onnx"] = "fake"
    detector_kind: Literal["rf_detr", "rt_detr", "yolo26"] = "rf_detr"
    detector_model: str = "models/rf_detr_small_fp16.engine"
    pose_model: str = "models/rtmw_l_133_fp16.engine"
    batch_buckets: list[int] = Field(default_factory=lambda: [1, 4, 8, 16])
    max_wait_ms: float = Field(default=6.0, ge=0.0, le=100.0)
    max_queue_size: int = Field(default=128, ge=1)
    max_people_per_frame: int = Field(default=16, ge=1, le=64)

    @field_validator("batch_buckets")
    @classmethod
    def _validate_buckets(cls, value: list[int]) -> list[int]:
        if not value or any(item < 1 for item in value):
            raise ValueError("batch_buckets must contain positive integers")
        return sorted(set(value))


class FaceReIDPoolConfig(StrictModel):
    backend: Literal["fake", "tensorrt", "onnx"] = "fake"
    face_detector_model: str = "models/scrfd_10g_fp16.engine"
    face_recog_model: str = "models/arcface_r100_fp16.engine"
    reid_model: str = "models/osnet_ain_x1_0_fp16.engine"
    batch_buckets: list[int] = Field(default_factory=lambda: [1, 4, 8, 16, 32])
    max_wait_ms: float = Field(default=6.0, ge=0.0, le=100.0)
    max_queue_size: int = Field(default=256, ge=1)
    identified_refresh_ms: int = Field(default=1000, ge=0, le=30000)
    unidentified_refresh_ms: int = Field(default=250, ge=0, le=30000)

    @property
    def recognition_model(self) -> str:
        """Which network the face vectors come from, whatever format or precision it is stored in."""
        if self.backend == "fake":
            return "fake"
        return re.sub(r"_(fp16|fp32|int8)$", "", Path(self.face_recog_model).stem)

    @field_validator("batch_buckets")
    @classmethod
    def _validate_buckets(cls, value: list[int]) -> list[int]:
        if not value or any(item < 1 for item in value):
            raise ValueError("batch_buckets must contain positive integers")
        return sorted(set(value))


class StereoDepthPoolConfig(StrictModel):
    backend: Literal["disabled", "fake", "tensorrt", "onnx", "sgbm"] = "fake"
    model: str = "models/fast_foundation_stereo_480x256_fp16.engine"
    target_hz: float = Field(default=8.0, gt=0.0, le=60.0)
    input_width: int = Field(default=480, ge=64)
    input_height: int = Field(default=256, ge=64)
    batch_buckets: list[int] = Field(default_factory=lambda: [1, 4, 8])
    max_wait_ms: float = Field(default=10.0, ge=0.0, le=100.0)
    max_queue_size: int = Field(default=64, ge=1)
    async_stereo: bool = False

    @field_validator("batch_buckets")
    @classmethod
    def _validate_buckets(cls, value: list[int]) -> list[int]:
        if not value or any(item < 1 for item in value):
            raise ValueError("batch_buckets must contain positive integers")
        return sorted(set(value))


class GpuPoolConfig(StrictModel):
    det_pose: DetPosePoolConfig = Field(default_factory=DetPosePoolConfig)
    face_reid: FaceReIDPoolConfig = Field(default_factory=FaceReIDPoolConfig)
    stereo_depth: StereoDepthPoolConfig = Field(default_factory=StereoDepthPoolConfig)


class SemanticVlmConfig(StrictModel):
    provider: Literal["sglang", "vllm", "llama_cpp", "openai_compat", "fake"] = "sglang"
    base_url: str = "http://127.0.0.1:30000/v1"
    model: str = "Qwen/Qwen3-VL-4B-Instruct-FP8"
    api_key_env: str = "VLM_API_KEY"
    timeout_s: float = Field(default=2.5, gt=0.1, le=30.0)
    max_image_edge: int = Field(default=768, ge=256, le=2048)
    jpeg_quality: int = Field(default=78, ge=30, le=95)
    max_marks: int = Field(default=6, ge=1, le=16)
    privacy_mask_names: bool = True
    max_concurrency: int = Field(default=16, ge=1, le=256)
    max_tokens: int = Field(default=256, ge=16, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    enable_thinking: bool = False
    response_format_json: bool = True
    stream: bool = False
    use_httpx: bool = True
    async_frame_semantic: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)
    fallback_provider: str | None = "dashscope"
    fallback_base_url: str | None = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    fallback_model: str | None = "qwen3.8-flash"
    fallback_api_key_env: str = "DASHSCOPE_API_KEY"


class GalleryConfig(BaseModel):
    """Where the faces are kept. Settings of the earlier library are ignored, like its files."""

    model_config = ConfigDict(extra="ignore")

    path: str = "data/faces.sqlite3"


class CompatV2Config(StrictModel):
    enabled: bool = True
    allow_identity_in_facts: bool = False
    people_ttl_ms: int = Field(default=500, ge=100, le=5000)


class ServerConfig(StrictModel):
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    gpu_pool: GpuPoolConfig = Field(default_factory=GpuPoolConfig)
    semantic_vlm: SemanticVlmConfig = Field(default_factory=SemanticVlmConfig)
    gallery: GalleryConfig = Field(default_factory=GalleryConfig)
    compat_v2: CompatV2Config = Field(default_factory=CompatV2Config)


# --- Host-side hot-reloadable calibration (never baked into GPU engines) ---


class StereoThresholds(StrictModel):
    near_field_min_m: float = Field(default=0.25, gt=0.05)
    near_field_max_m: float = Field(default=3.5, gt=0.5)
    engaged_zone_m: float = Field(default=2.0, gt=0.3)
    liveness_min_depth_std_m: float = Field(default=0.015, ge=0.0)
    hand_object_contact_m: float = Field(default=0.18, gt=0.02)


class WholeBodyThresholds(StrictModel):
    facing_max_yaw_deg: float = Field(default=28.0, gt=5.0, le=90.0)
    facing_max_pitch_deg: float = Field(default=24.0, gt=5.0, le=90.0)
    lip_mar_active_threshold: float = Field(default=0.018, gt=0.0)
    lip_window_frames: int = Field(default=8, ge=3, le=30)
    lip_min_mouth_width_px: float = Field(default=10.0, ge=0.0, le=200.0)
    lip_min_face_height_px: float = Field(default=42.0, ge=0.0, le=400.0)
    lip_max_yaw_deg: float = Field(default=48.0, ge=10.0, le=90.0)
    single_finger_min_ratio: float = Field(default=0.12, gt=0.0, le=1.0)
    hand_raised_min_box_height_px: float = Field(default=90.0, ge=0.0, le=1000.0)
    hand_raised_min_conf: float = Field(default=0.50, ge=0.1, le=0.95)
    wave_window_frames: int = Field(default=10, ge=4, le=30)
    wave_min_reversals: int = Field(default=2, ge=1, le=8)
    wave_min_amplitude_ratio: float = Field(default=0.15, gt=0.02, le=2.0)
    wave_head_exclusion_ratio: float = Field(default=0.28, ge=0.0, le=1.5)
    wave_min_box_height_px: float = Field(default=110.0, ge=0.0, le=1000.0)
    wave_min_wrist_conf: float = Field(default=0.50, ge=0.1, le=0.95)
    expr_window_frames: int = Field(default=6, ge=2, le=20)
    expr_delta_threshold: float = Field(default=0.05, gt=0.005, le=1.0)
    expr_min_inter_eye_px: float = Field(default=18.0, ge=0.0, le=300.0)
    expr_max_yaw_deg: float = Field(default=38.0, ge=10.0, le=90.0)


class IdentityThresholds(StrictModel):
    face_similarity_threshold: float = Field(default=0.42, ge=0.0, le=1.0)
    # Below this, a clear face is evidence of a different person; in between it is inconclusive
    face_reject_similarity: float = Field(default=0.25, ge=0.0, le=1.0)
    face_min_margin: float = Field(default=0.05, ge=0.0, le=1.0)
    face_vote_window: int = Field(default=7, ge=1, le=30)
    face_min_votes: int = Field(default=4, ge=1, le=30)
    reid_similarity_threshold: float = Field(default=0.68, ge=0.0, le=1.0)
    reid_hold_ms: int = Field(default=60000, ge=0)
    identity_hold_ms: int = Field(default=3000, ge=0)
    identity_track_hold_ms: int = Field(default=600000, ge=0)
    crowd_iou: float = Field(default=0.3, ge=0.0, le=1.0)


class AttentionWeights(StrictModel):
    doa: float = Field(default=0.35, ge=0.0, le=1.0)
    lip: float = Field(default=0.30, ge=0.0, le=1.0)
    facing: float = Field(default=0.20, ge=0.0, le=1.0)
    distance: float = Field(default=0.15, ge=0.0, le=1.0)


class AttentionThresholds(StrictModel):
    # Whether robot and brain are told whom to follow and where everybody is. While off, V3 still works
    # out whom the robot is talking with, because descriptions and emotions depend on it.
    send_gaze_target: bool = True
    doa_cone_deg: float = Field(default=22.0, gt=1.0, le=90.0)
    doa_fresh_ms: int = Field(default=1500, ge=100)
    speaker_post_dwell_ms: int = Field(default=3000, ge=0)
    wave_greet_dwell_ms: int = Field(default=2500, ge=300)
    wave_cooldown_ms: int = Field(default=6000, ge=500)
    newcomer_glance_ms: int = Field(default=1200, ge=0)
    newcomer_cooldown_ms: int = Field(default=8000, ge=0)
    ambient_switch_margin: float = Field(default=0.2, ge=0.0, le=1.0)
    ambient_switch_dwell_ms: int = Field(default=1500, ge=0)
    directive_default_ttl_ms: int = Field(default=8000, ge=500)
    person_left_grace_ms: int = Field(default=1000, ge=0, le=15000)
    far_entry_confirm_frames: int = Field(default=3, ge=1, le=30)
    near_entry_min_box_height_ratio: float = Field(default=0.22, ge=0.0, le=1.0)
    hand_raised_confirm_frames: int = Field(default=3, ge=1, le=30)
    hand_raised_cooldown_ms: int = Field(default=10000, ge=0, le=120000)
    passing_confirm_frames: int = Field(default=3, ge=1, le=30)
    passing_cooldown_ms: int = Field(default=8000, ge=0, le=120000)
    weights: AttentionWeights = Field(default_factory=AttentionWeights)


_RETIRED_TRIGGER_KEYS = {"visual_trigger_keywords", "hand_raised_vlm_cooldown_ms"}


class SemanticTriggerThresholds(StrictModel):
    # Background looks: at most one per min_event_interval_ms when something changes, else one per
    # heartbeat_interval_ms while somebody is there. Waving and hurrying past do not wait for that,
    # they only keep urgent_event_interval_ms between each other
    urgent_event_interval_ms: int = Field(default=1000, ge=0)
    min_event_interval_ms: int = Field(default=3000, ge=0)
    heartbeat_interval_ms: int = Field(default=15000, ge=500)
    # An event that already woke the VLM counts as new again only after this long without being seen
    event_rearm_ms: int = Field(default=3000, ge=0)
    asr_min_chars: int = Field(default=2, ge=1)
    # Speech recognisers wait for silence before they report the end of speech
    speech_end_lag_ms: int = Field(default=700, ge=0, le=3000)

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        """Calibration files written for earlier versions must keep loading."""
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in _RETIRED_TRIGGER_KEYS}
        return data


class MonocularThresholds(StrictModel):
    """Host-side hot-reloadable thresholds for single-stream RGB monocular perception."""

    enabled: bool = True
    eye_outer_span_m: float = Field(default=0.095, gt=0.04, le=0.20)
    face_height_m: float = Field(default=0.135, gt=0.05, le=0.30)
    shoulder_width_m: float = Field(default=0.38, gt=0.15, le=0.70)
    distance_ema_alpha: float = Field(default=0.35, gt=0.05, le=1.0)
    hand_object_contact_ratio: float = Field(default=0.24, gt=0.02, le=1.5)
    max_held_object_body_area_ratio: float = Field(default=0.45, gt=0.05, le=1.5)


class HostCalibrationConfig(StrictModel):
    stereo: StereoThresholds = Field(default_factory=StereoThresholds)
    mono: MonocularThresholds = Field(default_factory=MonocularThresholds)
    wholebody: WholeBodyThresholds = Field(default_factory=WholeBodyThresholds)
    identity: IdentityThresholds = Field(default_factory=IdentityThresholds)
    attention: AttentionThresholds = Field(default_factory=AttentionThresholds)
    semantic_trigger: SemanticTriggerThresholds = Field(default_factory=SemanticTriggerThresholds)


class StereoCameraProfile(StrictModel):
    """Camera intrinsics profile (defaults to 1280x720 RGB; auto-scales to any resolution)."""

    fx: float = Field(default=960.0, gt=1.0)
    fy: float = Field(default=960.0, gt=1.0)
    cx: float = Field(default=640.0, gt=0.0)
    cy: float = Field(default=360.0, gt=0.0)
    baseline_m: float = Field(default=0.065, gt=0.005, le=0.5)
    eye_width: int = Field(default=1280, ge=64)
    eye_height: int = Field(default=720, ge=64)
    camera_yaw_offset_deg: float = 0.0
    camera_pitch_offset_deg: float = 0.0


CameraProfile = StereoCameraProfile


class LiveCameraConfig(StrictModel):
    """A LiveKit camera that V3 watches itself. Server address and keys come from the environment."""

    room: str = ""  # empty: the room is called like the robot
    source: str = Field(default="camera-a", min_length=1)  # identity of the participant that publishes the camera
    max_fps: float = Field(default=15.0, gt=0.0, le=60.0)


class RobotProfile(StrictModel):
    tenant_id: str = "default"
    mic_mount: Literal["base", "head"] = "base"
    stereo: StereoCameraProfile = Field(default_factory=StereoCameraProfile)
    live_camera: LiveCameraConfig | None = None  # None: the robot pushes its frames


class RobotRegistryConfig(StrictModel):
    robots: dict[str, RobotProfile] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _name_rooms_after_their_robots(self) -> RobotRegistryConfig:
        for robot_id, profile in self.robots.items():
            if not robot_id or robot_id != robot_id.strip():
                raise ValueError(f"robot name {robot_id!r} is empty or has spaces around it")
            if profile.live_camera is not None and not profile.live_camera.room:
                profile.live_camera.room = robot_id
        return self

    def knows(self, robot_id: str) -> bool:
        """Robots that push their own frames need not be listed. Once V3 fetches the pictures itself, a
        name that is not listed can only be a mistyped one: it would never get a picture."""
        return robot_id in self.robots or not any(p.live_camera for p in self.robots.values())

    def profile_for(self, robot_id: str) -> RobotProfile:
        return self.robots.get(robot_id, RobotProfile())


class LiveCalibrationStore:
    """Thread-safe holder enabling hot threshold updates without engine rebuilds."""

    def __init__(self, initial: HostCalibrationConfig | None = None) -> None:
        self._lock = threading.RLock()
        self._config = initial or HostCalibrationConfig()
        self._version = 1

    @property
    def current(self) -> HostCalibrationConfig:
        with self._lock:
            return self._config

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def update(self, new_config: HostCalibrationConfig) -> int:
        with self._lock:
            self._config = new_config
            self._version += 1
            return self._version

    def patch(self, partial: dict) -> int:
        with self._lock:
            merged = _deep_merge(self._config.model_dump(), partial)
            self._config = HostCalibrationConfig.model_validate(merged)
            self._version += 1
            return self._version


def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_server_config(path: str | Path) -> ServerConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ServerConfig.model_validate(data)


def load_calibration_config(path: str | Path) -> HostCalibrationConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return HostCalibrationConfig.model_validate(data)


def load_robot_registry(path: str | Path) -> RobotRegistryConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return RobotRegistryConfig.model_validate(data)
