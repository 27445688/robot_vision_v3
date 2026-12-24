"""Multi-branch stateless shared GPU inference pool for RTX 4090 concurrency.

Each independent GPU branch runs on its own dedicated worker thread so concurrent
robots share one set of GPU model weights without CPU kernel-dispatch contention:
  Branch 1: DetPose (RF-DETR / YOLO26 + RTMW 133 keypoints)
  Branch 2: StereoDepth (Fast-FoundationStereo / SGBM, runs concurrently with Branch 1!)
  Branch 3: FaceReID (InsightFace SCRFD+ArcFace + OSNet body ReID)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable

from vision_v3.config import GpuPoolConfig, StereoCameraProfile
from vision_v3.core.types import StereoFrame
from vision_v3.inference.backends import (
    DetPoseBatchBackend,
    DetPoseRawOutput,
    FaceReIDBatchBackend,
    FaceReIDInput,
    FaceReIDRawOutput,
    FakeDetPoseBackend,
    FakeFaceReIDBackend,
    FakeStereoDepthBackend,
    SGBMStereoBackend,
    StereoDepthBatchBackend,
    StereoDepthInput,
    StereoDepthRawOutput,
    TensorRTDetPoseBackend,
    TensorRTFaceReIDBackend,
    TensorRTStereoBackend,
)
from vision_v3.inference.batcher import BatchResult, DynamicMicroBatcher
from vision_v3.perception.stereo import scaled_intrinsics


@dataclass(frozen=True, slots=True)
class FastPassOutput:
    det_pose: BatchResult[DetPoseRawOutput]
    face_reid: BatchResult[FaceReIDRawOutput] | None
    stereo_depth: BatchResult[StereoDepthRawOutput] | None

    @property
    def max_queue_wait_ms(self) -> float:
        waits = [self.det_pose.queue_wait_ms]
        if self.face_reid is not None:
            waits.append(self.face_reid.queue_wait_ms)
        if self.stereo_depth is not None:
            waits.append(self.stereo_depth.queue_wait_ms)
        return round(max(waits), 3)

    @property
    def total_infer_ms(self) -> float:
        # Branch 1 (det_pose) and Branch 2 (stereo) overlap in parallel; Branch 3 follows Branch 1.
        stage1 = max(
            self.det_pose.infer_ms,
            self.stereo_depth.infer_ms if self.stereo_depth is not None else 0.0,
        )
        stage2 = self.face_reid.infer_ms if self.face_reid is not None else 0.0
        return round(stage1 + stage2, 3)


def build_stereo_input(frame: StereoFrame, profile: StereoCameraProfile) -> StereoDepthInput:
    """Build a stereo request whose ``fx`` matches the resolution of the eyes actually received.

    ``profile.fx`` is calibrated at ``profile.eye_width``; using it unscaled on eyes of another
    width scales every metric depth by the same ratio (e.g. 2x too far for 640 px eyes on a
    1280 px profile).
    """
    if frame.right_bgr is None:
        raise ValueError("stereo depth requires a right-eye image")
    fx, _fy, _cx, _cy = scaled_intrinsics(profile, frame_width=frame.width, frame_height=frame.height)
    return StereoDepthInput(
        left_bgr=frame.left_bgr,
        right_bgr=frame.right_bgr,
        fx=fx,
        baseline_m=profile.baseline_m,
    )


class SharedGpuInferencePool:
    """Single GPU weight owner serving all RobotSessions via dynamic micro-batching."""

    def __init__(
        self,
        config: GpuPoolConfig | None = None,
        *,
        det_pose_backend: DetPoseBatchBackend | None = None,
        face_reid_backend: FaceReIDBatchBackend | None = None,
        stereo_backend: StereoDepthBatchBackend | None = None,
    ) -> None:
        self.config = config or GpuPoolConfig()
        self.det_pose_backend = det_pose_backend or _build_det_pose_backend(self.config)
        self.face_reid_backend = face_reid_backend or _build_face_reid_backend(self.config)
        self.stereo_backend = (
            stereo_backend if stereo_backend is not None else _build_stereo_backend(self.config)
        )

        self.det_pose_batcher = DynamicMicroBatcher(
            "det_pose",
            self.det_pose_backend.infer_batch,
            buckets=self.config.det_pose.batch_buckets,
            max_wait_ms=self.config.det_pose.max_wait_ms,
            max_queue_size=self.config.det_pose.max_queue_size,
        )
        self.face_reid_batcher = DynamicMicroBatcher(
            "face_reid",
            self.face_reid_backend.infer_batch,
            buckets=self.config.face_reid.batch_buckets,
            max_wait_ms=self.config.face_reid.max_wait_ms,
            max_queue_size=self.config.face_reid.max_queue_size,
        )
        self.stereo_batcher: DynamicMicroBatcher[StereoDepthInput, StereoDepthRawOutput] | None = (
            DynamicMicroBatcher(
                "stereo_depth",
                self.stereo_backend.infer_batch,
                buckets=self.config.stereo_depth.batch_buckets,
                max_wait_ms=self.config.stereo_depth.max_wait_ms,
                max_queue_size=self.config.stereo_depth.max_queue_size,
            )
            if self.stereo_backend is not None
            else None
        )

    async def infer_frame(
        self,
        frame: StereoFrame,
        stereo_profile: StereoCameraProfile,
        *,
        run_stereo: bool = True,
        should_run_face_reid: Callable[[DetPoseRawOutput], bool] | None = None,
    ) -> FastPassOutput:
        """Run DetPose and StereoDepth in parallel threads, then FaceReID for detected people."""
        det_task = asyncio.create_task(self.det_pose_batcher.submit(frame.left_bgr))
        stereo_task: asyncio.Task[BatchResult[StereoDepthRawOutput]] | None = None
        if (
            self.stereo_batcher is not None
            and run_stereo
            and frame.is_stereo
            and frame.right_bgr is not None
        ):
            stereo_task = asyncio.create_task(
                self.stereo_batcher.submit(build_stereo_input(frame, stereo_profile))
            )

        det_res = await det_task
        person_boxes = [p.box for p in det_res.value.people[: self.config.det_pose.max_people_per_frame]]
        face_res: BatchResult[FaceReIDRawOutput] | None = None
        if person_boxes and (should_run_face_reid is None or should_run_face_reid(det_res.value)):
            face_res = await self.face_reid_batcher.submit(
                FaceReIDInput(image_bgr=frame.left_bgr, person_boxes=person_boxes)
            )
        stereo_res = await stereo_task if stereo_task is not None else None
        return FastPassOutput(det_pose=det_res, face_reid=face_res, stereo_depth=stereo_res)

    def warmup(self) -> None:
        """Eagerly load active GPU backends at gateway startup to eliminate first-frame cold start."""
        for backend in (self.det_pose_backend, self.face_reid_backend, self.stereo_backend):
            if backend is None:
                continue
            loader = getattr(backend, "load", None)
            if callable(loader):
                loader()

    def stats(self) -> dict[str, object]:
        return {
            "det_pose": self.det_pose_batcher.stats(),
            "face_reid": self.face_reid_batcher.stats(),
            "stereo_depth": (
                self.stereo_batcher.stats()
                if self.stereo_batcher is not None
                else {"name": "stereo_depth", "enabled": False, "backend": "disabled", "total_items": 0}
            ),
        }

    def close(self) -> None:
        self.det_pose_batcher.close()
        self.face_reid_batcher.close()
        if self.stereo_batcher is not None:
            self.stereo_batcher.close()
        for backend in (self.det_pose_backend, self.face_reid_backend, self.stereo_backend):
            if backend is None:
                continue
            closer = getattr(backend, "close", None)
            if callable(closer):
                closer()


def _build_det_pose_backend(cfg: GpuPoolConfig) -> DetPoseBatchBackend:
    if cfg.det_pose.backend == "fake":
        return FakeDetPoseBackend()
    return TensorRTDetPoseBackend(
        cfg.det_pose.detector_model,
        cfg.det_pose.pose_model,
        detector_kind=cfg.det_pose.detector_kind,
        backend=cfg.det_pose.backend,
    )


def _build_face_reid_backend(cfg: GpuPoolConfig) -> FaceReIDBatchBackend:
    if cfg.face_reid.backend == "fake":
        return FakeFaceReIDBackend()
    return TensorRTFaceReIDBackend(
        cfg.face_reid.face_detector_model,
        cfg.face_reid.face_recog_model,
        cfg.face_reid.reid_model,
        backend=cfg.face_reid.backend,
    )


def _build_stereo_backend(cfg: GpuPoolConfig) -> StereoDepthBatchBackend | None:
    if cfg.stereo_depth.backend == "disabled":
        return None
    if cfg.stereo_depth.backend == "fake":
        return FakeStereoDepthBackend()
    if cfg.stereo_depth.backend == "sgbm":
        return SGBMStereoBackend()
    return TensorRTStereoBackend(
        cfg.stereo_depth.model,
        input_width=cfg.stereo_depth.input_width,
        input_height=cfg.stereo_depth.input_height,
        backend=cfg.stereo_depth.backend,
    )
