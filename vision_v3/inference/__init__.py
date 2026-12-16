"""Stateless shared GPU inference pools with dedicated worker threads and TRT batch bucketing."""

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
    StereoDepthRawOutput,
    TensorRTDetPoseBackend,
    TensorRTFaceReIDBackend,
    TensorRTStereoBackend,
)
from vision_v3.inference.batcher import BatchResult, DynamicMicroBatcher
from vision_v3.inference.pool import SharedGpuInferencePool

__all__ = [
    "BatchResult",
    "DetPoseBatchBackend",
    "DetPoseRawOutput",
    "DynamicMicroBatcher",
    "FaceReIDBatchBackend",
    "FaceReIDInput",
    "FaceReIDRawOutput",
    "FakeDetPoseBackend",
    "FakeFaceReIDBackend",
    "FakeStereoDepthBackend",
    "SGBMStereoBackend",
    "SharedGpuInferencePool",
    "StereoDepthBatchBackend",
    "StereoDepthRawOutput",
    "TensorRTDetPoseBackend",
    "TensorRTFaceReIDBackend",
    "TensorRTStereoBackend",
]
