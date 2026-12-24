"""Pluggable GPU inference backends (Raw outputs only; all thresholds live on Host).

Commercial-clean default model family:
- Detector : RF-DETR / RT-DETR (Apache-2.0) or pluggable YOLO26
- WholeBody: RTMPose-WholeBody / RTMW 133 keypoints (Apache-2.0)
- Face/ReID: InsightFace (SCRFD + ArcFace) + OSNet-AIN
- Stereo   : Fast-FoundationStereo (NVIDIA Open Model) or OpenCV SGBM fallback
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from vision_v3.core.types import Box, Keypoints133


@dataclass(slots=True)
class RawPersonDetPose:
    box: Box
    confidence: float
    keypoints: Keypoints133 | None = None
    track_id: int | None = None


@dataclass(slots=True)
class RawObjectDet:
    label: str
    box: Box
    confidence: float
    track_id: int | None = None


@dataclass(slots=True)
class DetPoseRawOutput:
    people: list[RawPersonDetPose] = field(default_factory=list)
    objects: list[RawObjectDet] = field(default_factory=list)


@dataclass(slots=True)
class FaceReIDInput:
    image_bgr: np.ndarray
    person_boxes: list[Box]


@dataclass(slots=True)
class RawFaceResult:
    box: Box
    confidence: float
    embedding: np.ndarray  # L2-normalized vector
    landmarks5: np.ndarray | None = None


@dataclass(slots=True)
class FaceReIDRawOutput:
    faces: list[RawFaceResult] = field(default_factory=list)
    body_reid_embeddings: list[np.ndarray | None] = field(default_factory=list)


@dataclass(slots=True)
class StereoDepthInput:
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    fx: float  # focal length in pixels at the resolution of left_bgr / right_bgr
    baseline_m: float


@dataclass(slots=True)
class StereoDepthRawOutput:
    depth_map_m: np.ndarray  # float32 (H, W) in meters, 0 for invalid


class DetPoseBatchBackend(Protocol):
    def infer_batch(self, images_bgr: list[np.ndarray], bucket_size: int) -> list[DetPoseRawOutput]: ...


class FaceReIDBatchBackend(Protocol):
    def infer_batch(self, items: list[FaceReIDInput], bucket_size: int) -> list[FaceReIDRawOutput]: ...
    def embed_crop(self, face_bgr: np.ndarray) -> np.ndarray | None: ...
    def weights_signature(self) -> dict[str, Any]: ...


class StereoDepthBatchBackend(Protocol):
    def infer_batch(self, items: list[StereoDepthInput], bucket_size: int) -> list[StereoDepthRawOutput]: ...


# ======================== Offline Deterministic Fakes ========================


def _synthetic_keypoints_for_box(
    box: Box,
    *,
    yaw_deg: float = 0.0,
    mouth_open_ratio: float = 0.05,
    single_finger: bool = False,
    smile_lift: float = 0.0,
    right_wrist_raised: bool = False,
    right_wrist_dx: float = 0.0,
    right_wrist_near_head: bool = False,
) -> Keypoints133:
    """Build geometrically consistent 133 COCO-WholeBody keypoints inside ``box``."""
    pts = np.zeros((133, 3), dtype=np.float32)
    pts[:, 2] = 0.92
    cx, cy = box.center
    w, h = box.width, box.height
    # Body (17): nose=0, L/R eye=1,2, L/R ear=3,4, L/R shoulder=5,6, elbow=7,8, wrist=9,10
    face_cy = box.y1 + h * 0.18
    face_w = w * 0.34
    face_h = h * 0.22
    yaw_shift = math.sin(math.radians(yaw_deg)) * face_w * 0.28
    pts[0] = [cx + yaw_shift, face_cy, 0.95]
    pts[1] = [cx - face_w * 0.18 + yaw_shift * 0.6, face_cy - face_h * 0.12, 0.95]
    pts[2] = [cx + face_w * 0.18 + yaw_shift * 0.6, face_cy - face_h * 0.12, 0.95]
    pts[3] = [cx - face_w * 0.45, face_cy, 0.92]
    pts[4] = [cx + face_w * 0.45, face_cy, 0.92]
    pts[5] = [cx - w * 0.32, box.y1 + h * 0.38, 0.94]
    pts[6] = [cx + w * 0.32, box.y1 + h * 0.38, 0.94]
    pts[9] = [cx - w * 0.25, box.y1 + h * 0.65, 0.90]
    if right_wrist_near_head:
        pts[10] = [cx + face_w * 0.35 + right_wrist_dx, face_cy - face_h * 0.05, 0.94]
    elif right_wrist_raised:
        pts[10] = [cx + w * 0.44 + right_wrist_dx, box.y1 + h * 0.22, 0.94]
    else:
        pts[10] = [cx + w * 0.25 + right_wrist_dx, box.y1 + h * 0.65, 0.90]

    # Face 68 landmarks at indices 23..90 (relative index 0..67)
    # Use projective 3D yaw geometry: eye half-width foreshortens by cos(yaw),
    # nose tip protrudes forward by ~0.60 * eye_half_width -> shifts by sin(yaw).
    yaw_rad = math.radians(max(-80.0, min(80.0, yaw_deg)))
    eye_half = face_w * 0.30
    eye_half_proj = max(2.0, eye_half * math.cos(yaw_rad))
    nose_shift = eye_half * 0.60 * math.sin(yaw_rad)
    for i in range(68):
        pts[23 + i] = [cx, face_cy, 0.85]
    pts[23 + 30] = [cx + nose_shift, face_cy, 0.96]  # nose tip
    pts[23 + 8] = [cx + nose_shift * 0.3, face_cy + face_h * 0.48, 0.95]  # chin

    # Eyebrows (19=left center, 24=right center)
    eye_y = face_cy - face_h * 0.14
    pts[23 + 19] = [cx - eye_half_proj * 0.7, eye_y - face_h * 0.16, 0.94]
    pts[23 + 24] = [cx + eye_half_proj * 0.7, eye_y - face_h * 0.16, 0.94]

    # Left eye (36..41) & Right eye (42..47)
    eye_w = max(3.0, eye_half_proj * 0.55)
    eye_h = eye_w * 0.32
    lx_out, lx_in = cx - eye_half_proj, cx - eye_half_proj + eye_w
    pts[23 + 36] = [lx_out, eye_y, 0.96]
    pts[23 + 39] = [lx_in, eye_y, 0.96]
    pts[23 + 37] = [lx_out + eye_w * 0.33, eye_y - eye_h * 0.5, 0.95]
    pts[23 + 38] = [lx_out + eye_w * 0.66, eye_y - eye_h * 0.5, 0.95]
    pts[23 + 41] = [lx_out + eye_w * 0.33, eye_y + eye_h * 0.5, 0.95]
    pts[23 + 40] = [lx_out + eye_w * 0.66, eye_y + eye_h * 0.5, 0.95]

    rx_in, rx_out = cx + eye_half_proj - eye_w, cx + eye_half_proj
    pts[23 + 42] = [rx_in, eye_y, 0.96]
    pts[23 + 45] = [rx_out, eye_y, 0.96]
    pts[23 + 43] = [rx_in + eye_w * 0.33, eye_y - eye_h * 0.5, 0.95]
    pts[23 + 44] = [rx_in + eye_w * 0.66, eye_y - eye_h * 0.5, 0.95]
    pts[23 + 47] = [rx_in + eye_w * 0.33, eye_y + eye_h * 0.5, 0.95]
    pts[23 + 46] = [rx_in + eye_w * 0.66, eye_y + eye_h * 0.5, 0.95]

    # Mouth outer corners (48, 54) and midpoints (51, 57) with optional smile lift
    mouth_y = face_cy + face_h * 0.24
    mouth_half_w = face_w * (0.20 + 0.08 * smile_lift) * math.cos(yaw_rad)
    corner_lift_px = face_h * 0.14 * smile_lift
    pts[23 + 48] = [cx - mouth_half_w + nose_shift * 0.35, mouth_y - corner_lift_px, 0.95]
    pts[23 + 54] = [cx + mouth_half_w + nose_shift * 0.35, mouth_y - corner_lift_px, 0.95]
    pts[23 + 51] = [cx + nose_shift * 0.35, mouth_y - face_h * 0.03, 0.95]
    pts[23 + 57] = [cx + nose_shift * 0.35, mouth_y + face_h * 0.04, 0.95]

    # Inner lips: 60..67 (60=left, 64=right, 61/62/63=top, 65/66/67=bottom)
    mouth_w = face_w * 0.32
    mouth_half_h = max(0.5, mouth_w * mouth_open_ratio * 0.5)
    pts[23 + 60] = [cx - mouth_w * 0.5, mouth_y, 0.95]
    pts[23 + 64] = [cx + mouth_w * 0.5, mouth_y, 0.95]
    for idx, dx in ((61, -0.18), (62, 0.0), (63, 0.18)):
        pts[23 + idx] = [cx + mouth_w * dx, mouth_y - mouth_half_h, 0.95]
    for idx, dx in ((67, -0.18), (66, 0.0), (65, 0.18)):
        pts[23 + idx] = [cx + mouth_w * dx, mouth_y + mouth_half_h, 0.95]

    # Hands (left 91..111, right 112..132): default folded near wrists
    for base_idx, wx, wy in ((91, pts[9, 0], pts[9, 1]), (112, pts[10, 0], pts[10, 1])):
        for j in range(21):
            pts[base_idx + j] = [wx + (j % 5) * 2.0, wy - (j // 5) * 2.0, 0.85]
    if single_finger:
        # Extend right index finger (112 + 5..8) upward clearly above other curled fingers
        wx, wy = float(pts[10, 0]), float(pts[10, 1])
        pts[112 + 0] = [wx, wy, 0.95]  # wrist
        for step, j in enumerate((5, 6, 7, 8), start=1):
            pts[112 + j] = [wx, wy - step * (h * 0.05), 0.95]
        for finger_base in (9, 13, 17):
            pts[112 + finger_base] = [wx + 8.0, wy - h * 0.04, 0.92]
            pts[112 + finger_base + 3] = [wx + 8.0, wy - h * 0.02, 0.92]

    return Keypoints133(points=pts)


class FakeDetPoseBackend:
    """Fast deterministic backend for offline testing and concurrency benchmarks."""

    def __init__(
        self,
        *,
        simulated_base_ms: float = 0.0,
        simulated_per_item_ms: float = 0.0,
        scene_provider: Any | None = None,
    ) -> None:
        self.simulated_base_ms = simulated_base_ms
        self.simulated_per_item_ms = simulated_per_item_ms
        self.scene_provider = scene_provider
        self.calls = 0

    def infer_batch(self, images_bgr: list[np.ndarray], bucket_size: int) -> list[DetPoseRawOutput]:
        self.calls += 1
        if self.simulated_base_ms > 0 or self.simulated_per_item_ms > 0:
            time.sleep((self.simulated_base_ms + self.simulated_per_item_ms * len(images_bgr)) / 1000.0)
        outputs: list[DetPoseRawOutput] = []
        for img in images_bgr:
            if callable(self.scene_provider):
                outputs.append(self.scene_provider(img))
                continue
            h, w = img.shape[:2]
            box = Box(w * 0.25, h * 0.12, w * 0.75, h * 0.95)
            outputs.append(
                DetPoseRawOutput(
                    people=[
                        RawPersonDetPose(
                            box=box,
                            confidence=0.93,
                            keypoints=_synthetic_keypoints_for_box(box),
                            track_id=1,
                        )
                    ],
                    objects=[],
                )
            )
        return outputs


class FakeFaceReIDBackend:
    """Deterministic unit-vector embedding generator from image crops (zero GPU needed)."""

    def __init__(
        self,
        *,
        dim: int = 128,
        simulated_base_ms: float = 0.0,
        simulated_per_item_ms: float = 0.0,
    ) -> None:
        self.dim = dim
        self.simulated_base_ms = simulated_base_ms
        self.simulated_per_item_ms = simulated_per_item_ms
        self.calls = 0

    def weights_signature(self) -> dict[str, Any]:
        return {"backend": "fake_arcface", "dim": self.dim, "version": "v3-test"}

    def embed_crop(self, face_bgr: np.ndarray) -> np.ndarray | None:
        if face_bgr is None or face_bgr.size == 0:
            return None
        # Deterministic embedding driven by coarse RGB statistics so similar crops cluster together
        mean_bgr = face_bgr.reshape(-1, 3).mean(axis=0)
        key = f"{int(mean_bgr[0] // 8)}:{int(mean_bgr[1] // 8)}:{int(mean_bgr[2] // 8)}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-8)

    def infer_batch(self, items: list[FaceReIDInput], bucket_size: int) -> list[FaceReIDRawOutput]:
        self.calls += 1
        if self.simulated_base_ms > 0 or self.simulated_per_item_ms > 0:
            time.sleep((self.simulated_base_ms + self.simulated_per_item_ms * len(items)) / 1000.0)
        results: list[FaceReIDRawOutput] = []
        for item in items:
            h, w = item.image_bgr.shape[:2]
            faces: list[RawFaceResult] = []
            reids: list[np.ndarray | None] = []
            for pbox in item.person_boxes:
                clipped = pbox.clipped(w, h)
                fw = clipped.width * 0.42
                fh = clipped.height * 0.28
                cx = clipped.center[0]
                fbox = Box(
                    cx - fw * 0.5,
                    clipped.y1 + clipped.height * 0.04,
                    cx + fw * 0.5,
                    clipped.y1 + clipped.height * 0.04 + fh,
                ).clipped(w, h)
                ib = fbox.to_int()
                fcrop = item.image_bgr[ib["y1"] : max(ib["y1"] + 1, ib["y2"]), ib["x1"] : max(ib["x1"] + 1, ib["x2"])]
                emb = self.embed_crop(fcrop)
                if emb is not None:
                    faces.append(RawFaceResult(box=fbox, confidence=0.94, embedding=emb))
                pb = clipped.to_int()
                bcrop = item.image_bgr[pb["y1"] : max(pb["y1"] + 1, pb["y2"]), pb["x1"] : max(pb["x1"] + 1, pb["x2"])]
                reids.append(self.embed_crop(bcrop))
            results.append(FaceReIDRawOutput(faces=faces, body_reid_embeddings=reids))
        return results


class FakeStereoDepthBackend:
    """Deterministic stereo depth generator (supports realistic face relief for liveness testing)."""

    def __init__(
        self,
        *,
        default_depth_m: float = 1.0,
        planar_spoof: bool = False,
        simulated_base_ms: float = 0.0,
        simulated_per_item_ms: float = 0.0,
    ) -> None:
        self.default_depth_m = default_depth_m
        self.planar_spoof = planar_spoof
        self.simulated_base_ms = simulated_base_ms
        self.simulated_per_item_ms = simulated_per_item_ms
        self.calls = 0

    def infer_batch(self, items: list[StereoDepthInput], bucket_size: int) -> list[StereoDepthRawOutput]:
        self.calls += 1
        if self.simulated_base_ms > 0 or self.simulated_per_item_ms > 0:
            time.sleep((self.simulated_base_ms + self.simulated_per_item_ms * len(items)) / 1000.0)
        outputs: list[StereoDepthRawOutput] = []
        for item in items:
            h, w = item.left_bgr.shape[:2]
            depth = np.full((h, w), self.default_depth_m, dtype=np.float32)
            if not self.planar_spoof:
                # Realistic 3D human facial relief (~2.5cm nose-to-cheek depth std inside face ROI)
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                cx_rel = (xx - w * 0.5) / max(1.0, w * 0.06)
                cy_rel = (yy - h * 0.27) / max(1.0, h * 0.08)
                nose_bump = -0.10 * np.exp(-0.5 * (cx_rel ** 2 + cy_rel ** 2))
                depth = np.clip(depth + nose_bump, 0.25, 5.0).astype(np.float32)
            outputs.append(StereoDepthRawOutput(depth_map_m=depth))
        return outputs


class SGBMStereoBackend:
    """Real OpenCV StereoSGBM backend for CPU/dev testing with calibrated stereo frames."""

    def __init__(self, *, num_disparities: int = 64, block_size: int = 5) -> None:
        import cv2

        self._cv2 = cv2
        self._matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=max(16, (num_disparities // 16) * 16),
            blockSize=block_size,
            P1=8 * 3 * block_size * block_size,
            P2=32 * 3 * block_size * block_size,
            uniquenessRatio=10,
            speckleWindowSize=50,
            speckleRange=2,
        )

    def infer_batch(self, items: list[StereoDepthInput], bucket_size: int) -> list[StereoDepthRawOutput]:
        outputs: list[StereoDepthRawOutput] = []
        for item in items:
            left_gray = self._cv2.cvtColor(item.left_bgr, self._cv2.COLOR_BGR2GRAY)
            right_gray = self._cv2.cvtColor(item.right_bgr, self._cv2.COLOR_BGR2GRAY)
            disp = self._matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
            depth = np.zeros_like(disp, dtype=np.float32)
            valid = disp > 1.0
            depth[valid] = (item.fx * item.baseline_m) / disp[valid]
            outputs.append(StereoDepthRawOutput(depth_map_m=depth))
        return outputs


# ==================== Production TensorRT / ONNX-GPU Backends ====================


class TensorRTDetPoseBackend:
    """Production TensorRT 10/11 & ONNX-GPU wrapper for RF-DETR/RT-DETR + RTMW-133."""

    def __init__(
        self,
        detector_engine: str,
        pose_engine: str,
        *,
        detector_kind: str = "rf_detr",
        backend: str = "tensorrt",
    ) -> None:
        from vision_v3.inference.gpu_backends import GpuDetPoseBackend

        self.detector_engine = detector_engine
        self.pose_engine = pose_engine
        self.detector_kind = detector_kind
        self.backend = backend
        self._impl = GpuDetPoseBackend(
            detector_engine,
            pose_engine,
            backend=backend,
            detector_kind=detector_kind,
        )

    def load(self) -> "TensorRTDetPoseBackend":
        self._impl.load()
        return self

    def close(self) -> None:
        self._impl.close()

    def infer_batch(self, images_bgr: list[np.ndarray], bucket_size: int) -> list[DetPoseRawOutput]:
        return self._impl.infer_batch(images_bgr, bucket_size)


class TensorRTFaceReIDBackend:
    """Production TensorRT/ONNX-GPU wrapper for InsightFace (SCRFD+ArcFace) + OSNet ReID."""

    def __init__(
        self,
        detector_engine: str,
        recog_engine: str,
        reid_engine: str,
        *,
        backend: str = "tensorrt",
    ) -> None:
        from vision_v3.inference.gpu_backends import GpuFaceReIDBackend

        self.detector_engine = detector_engine
        self.recog_engine = recog_engine
        self.reid_engine = reid_engine
        self.backend = backend
        self._impl = GpuFaceReIDBackend(
            detector_engine,
            recog_engine,
            reid_engine,
            backend=backend,
        )

    def load(self) -> "TensorRTFaceReIDBackend":
        self._impl.load()
        return self

    def close(self) -> None:
        self._impl.close()

    def weights_signature(self) -> dict[str, Any]:
        return self._impl.weights_signature()

    def embed_crop(self, face_bgr: np.ndarray) -> np.ndarray | None:
        return self._impl.embed_crop(face_bgr)

    def infer_batch(self, items: list[FaceReIDInput], bucket_size: int) -> list[FaceReIDRawOutput]:
        return self._impl.infer_batch(items, bucket_size)


class TensorRTStereoBackend:
    """Production TensorRT/ONNX-GPU wrapper for NVIDIA Fast-FoundationStereo."""

    def __init__(
        self,
        engine_path: str,
        *,
        input_width: int = 480,
        input_height: int = 256,
        backend: str = "tensorrt",
    ) -> None:
        from vision_v3.inference.gpu_backends import GpuStereoDepthBackend

        self.engine_path = engine_path
        self.input_width = input_width
        self.input_height = input_height
        self.backend = backend
        self._impl = GpuStereoDepthBackend(
            engine_path,
            backend=backend,
            input_width=input_width,
            input_height=input_height,
        )

    def load(self) -> "TensorRTStereoBackend":
        self._impl.load()
        return self

    def close(self) -> None:
        self._impl.close()

    def infer_batch(self, items: list[StereoDepthInput], bucket_size: int) -> list[StereoDepthRawOutput]:
        return self._impl.infer_batch(items, bucket_size)
