"""Global-shutter Side-by-Side (SxS) stereo splitting, 3D projection, and liveness checks.

All metric calculations happen on the host using raw stereo depth / disparities so
liveness thresholds and near-field bounds can be hot-reloaded without engine rebuilds.
"""

from __future__ import annotations

import math

import numpy as np

from vision_v3.config import StereoCameraProfile
from vision_v3.core.types import Box, Vec3


def split_sxs_stereo(sxs_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy NumPy slice split of a hardware-synchronized Side-by-Side frame."""
    if sxs_bgr.ndim < 2:
        raise ValueError("stereo frame must be at least 2D")
    width = int(sxs_bgr.shape[1])
    if width < 2 or width % 2 != 0:
        raise ValueError(f"Side-by-Side stereo width must be even and >= 2, got {width}")
    half = width // 2
    return sxs_bgr[:, :half], sxs_bgr[:, half:]


def scaled_intrinsics(
    profile: StereoCameraProfile,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> tuple[float, float, float, float]:
    """Scale camera intrinsics ``(fx, fy, cx, cy)`` cleanly to any resolution/orientation.

    Principal point ``(cx, cy)`` scales per axis; focal length scales isotropically by the
    long-edge ratio so square pixels are preserved across 480p/720p/1080p/4K and portrait frames.
    """
    if frame_width is None and frame_height is None:
        return profile.fx, profile.fy, profile.cx, profile.cy
    fw = float(frame_width if frame_width is not None else profile.eye_width)
    fh = float(frame_height if frame_height is not None else profile.eye_height)
    sx = fw / float(profile.eye_width)
    sy = fh / float(profile.eye_height)
    scale_f = max(fw, fh) / float(max(profile.eye_width, profile.eye_height))
    return profile.fx * scale_f, profile.fy * scale_f, profile.cx * sx, profile.cy * sy


def pixel_depth_to_vec3(
    u: float,
    v: float,
    z_m: float,
    profile: StereoCameraProfile,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> Vec3 | None:
    """Back-project pixel (u, v) + metric depth z_m into camera 3D meters."""
    if not (math.isfinite(z_m) and z_m > 0.05):
        return None
    fx, fy, cx, cy = scaled_intrinsics(profile, frame_width=frame_width, frame_height=frame_height)
    x = (u - cx) * z_m / fx
    y = (v - cy) * z_m / fy
    return Vec3(x=float(x), y=float(y), z=float(z_m))


def triangulate_disparity(
    u_left: float,
    v_left: float,
    u_right: float,
    profile: StereoCameraProfile,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> Vec3 | None:
    """Direct epipolar stereo triangulation for matched left/right keypoints (zero neural cost)."""
    disparity = float(u_left - u_right)
    if not math.isfinite(disparity) or disparity <= 0.5:
        return None
    fx, _fy, _cx, _cy = scaled_intrinsics(profile, frame_width=frame_width, frame_height=frame_height)
    z_m = (fx * profile.baseline_m) / disparity
    return pixel_depth_to_vec3(
        u_left,
        v_left,
        z_m,
        profile,
        frame_width=frame_width,
        frame_height=frame_height,
    )


def camera_to_robot_angles(
    vec3: Vec3,
    *,
    neck_yaw_deg: float,
    neck_pitch_deg: float,
    profile: StereoCameraProfile,
) -> tuple[float, float]:
    """Transform camera-frame 3D vector into robot-base (azimuth_deg, elevation_deg).

    Sign convention:
      +azimuth = robot's LEFT, -azimuth = robot's RIGHT
      +elevation = UP, -elevation = DOWN
    """
    az = vec3.camera_azimuth_deg + profile.camera_yaw_offset_deg + neck_yaw_deg
    el = vec3.camera_elevation_deg + profile.camera_pitch_offset_deg + neck_pitch_deg
    # Normalize azimuth to [-180, 180]
    az = ((az + 180.0) % 360.0) - 180.0
    el = max(-90.0, min(90.0, el))
    return round(az, 2), round(el, 2)


def sample_depth_median(
    depth_map_m: np.ndarray | None,
    box: Box,
    *,
    frame_width: int,
    frame_height: int,
    min_m: float = 0.25,
    max_m: float = 3.5,
    inner_shrink: float = 0.2,
) -> float | None:
    """Robust inner-ROI median metric depth (avoids background bleed around box borders)."""
    if depth_map_m is None or depth_map_m.size == 0 or not box.is_valid():
        return None
    dh, dw = depth_map_m.shape[:2]
    sx = dw / max(1, frame_width)
    sy = dh / max(1, frame_height)
    pad_x = box.width * inner_shrink
    pad_y = box.height * inner_shrink
    x1 = max(0, min(dw - 1, int(round((box.x1 + pad_x) * sx))))
    y1 = max(0, min(dh - 1, int(round((box.y1 + pad_y) * sy))))
    x2 = max(x1 + 1, min(dw, int(round((box.x2 - pad_x) * sx))))
    y2 = max(y1 + 1, min(dh, int(round((box.y2 - pad_y) * sy))))
    patch = depth_map_m[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch) & (patch >= min_m) & (patch <= max_m)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def check_face_liveness(
    depth_map_m: np.ndarray | None,
    face_box: Box,
    *,
    frame_width: int,
    frame_height: int,
    min_depth_std_m: float = 0.015,
    min_m: float = 0.25,
    max_m: float = 3.5,
) -> tuple[bool, float | None]:
    """Stereo 3D anti-spoofing: real faces exhibit >=1.5cm nose-to-cheek relief; flat screens do not."""
    if depth_map_m is None or depth_map_m.size == 0 or not face_box.is_valid():
        return True, None
    dh, dw = depth_map_m.shape[:2]
    sx = dw / max(1, frame_width)
    sy = dh / max(1, frame_height)
    x1 = max(0, min(dw - 1, int(round(face_box.x1 * sx))))
    y1 = max(0, min(dh - 1, int(round(face_box.y1 * sy))))
    x2 = max(x1 + 1, min(dw, int(round(face_box.x2 * sx))))
    y2 = max(y1 + 1, min(dh, int(round(face_box.y2 * sy))))
    patch = depth_map_m[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch) & (patch >= min_m) & (patch <= max_m)]
    if valid.size < 16:
        return True, None
    # Trim extreme 5% outliers (background ears/hair) before computing 3D facial relief std
    low, high = np.percentile(valid, [5, 95])
    trimmed = valid[(valid >= low) & (valid <= high)]
    if trimmed.size < 8:
        return True, None
    std_m = float(np.std(trimmed))
    return (std_m >= min_depth_std_m), round(std_m, 4)
