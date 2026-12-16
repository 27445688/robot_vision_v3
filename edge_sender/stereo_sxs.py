"""Reference embedded global-shutter Side-by-Side (SxS) stereo packer & telemetry framing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vision_v3.contracts.messages import EmbeddedTelemetry, StereoFrameMeta


@dataclass(frozen=True, slots=True)
class PackedStereoPacket:
    meta: StereoFrameMeta
    sxs_bgr: np.ndarray
    telemetry: EmbeddedTelemetry | None = None


def pack_sxs_stereo(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """Horizontally pack hardware-synchronized left & right global-shutter frames into one stream."""
    if left_bgr.shape != right_bgr.shape:
        raise ValueError(f"left/right stereo shapes must match: {left_bgr.shape} vs {right_bgr.shape}")
    return np.ascontiguousarray(np.concatenate([left_bgr, right_bgr], axis=1))


def build_stereo_packet(
    *,
    robot_id: str,
    frame_id: int,
    device_ts_ms: int,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    neck_yaw_deg: float = 0.0,
    neck_pitch_deg: float = 0.0,
    head_moving: bool = False,
    doa_deg: float | None = None,
    doa_confidence: float = 0.0,
    vad_active: bool = False,
) -> PackedStereoPacket:
    sxs = pack_sxs_stereo(left_bgr, right_bgr)
    meta = StereoFrameMeta(
        robot_id=robot_id,
        frame_id=frame_id,
        device_ts_ms=device_ts_ms,
        layout="sxs",
        width=int(sxs.shape[1]),
        height=int(sxs.shape[0]),
        neck_yaw_deg=neck_yaw_deg,
        neck_pitch_deg=neck_pitch_deg,
        head_moving=head_moving,
    )
    tel = EmbeddedTelemetry(
        robot_id=robot_id,
        device_ts_ms=device_ts_ms,
        neck_yaw_deg=neck_yaw_deg,
        neck_pitch_deg=neck_pitch_deg,
        head_moving=head_moving,
        doa_deg=doa_deg,
        doa_confidence=doa_confidence,
        vad_active=vad_active,
    )
    return PackedStereoPacket(meta=meta, sxs_bgr=sxs, telemetry=tel)
