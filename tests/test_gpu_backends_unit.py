"""Offline unit tests for GPU fast-layer backend helpers and full-GPU 5090 config."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision_v3.config import StereoCameraProfile, load_server_config
from vision_v3.core.types import StereoFrame
from vision_v3.inference.gpu_backends import (
    COCO91_LABELS,
    GpuFaceReIDBackend,
    GpuStereoDepthBackend,
    _l2_normalize,
    _nms_xyxy,
    _preprocess_osnet_crops,
)
from vision_v3.inference.pool import build_stereo_input
from vision_v3.inference.trt_runtime import resolve_model_path


def test_5090_full_gpu_config_strict_validation() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_server_config(root / "config/server.5090_full_gpu.json")
    assert cfg.gpu_pool.det_pose.backend == "tensorrt"
    assert cfg.gpu_pool.face_reid.backend == "tensorrt"
    assert cfg.gpu_pool.stereo_depth.backend == "tensorrt"
    assert cfg.gpu_pool.det_pose.detector_model.startswith("models/")
    assert cfg.gpu_pool.face_reid.face_detector_model.startswith("models/")
    assert cfg.gpu_pool.face_reid.identified_refresh_ms == 1000
    assert cfg.gpu_pool.stereo_depth.model.startswith("models/")
    assert cfg.gpu_pool.stereo_depth.input_width % 32 == 0
    assert cfg.gpu_pool.stereo_depth.input_height % 32 == 0
    assert cfg.semantic_vlm.model == "Qwen4-35B-A3B"
    assert cfg.semantic_vlm.base_url == "http://127.0.0.1:8888/v1"


def test_gpu_backend_nms_and_l2_and_coco_labels() -> None:
    boxes = np.array([[0, 0, 100, 100], [5, 5, 102, 102], [200, 200, 300, 300]], dtype=np.float32)
    scores = np.array([0.95, 0.80, 0.90], dtype=np.float32)
    keep = _nms_xyxy(boxes, scores, iou_thr=0.5)
    assert keep == [0, 2]

    vec = _l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32))
    assert COCO91_LABELS[1] == "person"
    assert COCO91_LABELS[47] == "cup"

    # Regression: verify OSNet preprocessing subtracts RGB ImageNet means on the exact R/G/B channels
    bgr = np.zeros((256, 128, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10   # B
    bgr[:, :, 1] = 20   # G
    bgr[:, :, 2] = 200  # R
    blob = _preprocess_osnet_crops([bgr])
    assert blob.shape == (1, 3, 256, 128)
    assert np.isclose(blob[0, 0, 0, 0], (200.0 - 123.675) / 58.395, atol=1e-5)
    assert np.isclose(blob[0, 1, 0, 0], (20.0 - 116.28) / 57.12, atol=1e-5)
    assert np.isclose(blob[0, 2, 0, 0], (10.0 - 103.53) / 57.375, atol=1e-5)


def test_resolve_model_path_and_scrfd_dynamic_batch_decode(tmp_path: Path) -> None:
    # Existing relative path resolves to project root even if passed relative
    resolved = resolve_model_path("config/server.5090_full_gpu.json")
    assert resolved.exists()
    # Non-existent relative path preserves Path cleanly
    missing = resolve_model_path("models/definitely_missing_test_file.engine")
    assert missing.name == "definitely_missing_test_file.engine"

    # Mock dynamic-batch [B, N, C] SCRFD runner
    class _MockDynScrfd:
        input_names = ["input.1"]
        output_names = [f"o{i}" for i in range(9)]
        max_batch_size = 16

        def run(self, inputs):
            b = inputs["input.1"].shape[0]
            outs = {}
            sizes = (12800, 3200, 800)
            for idx, n in enumerate(sizes):
                sc = np.zeros((b, n, 1), dtype=np.float32)
                bb = np.zeros((b, n, 4), dtype=np.float32)
                kp = np.zeros((b, n, 10), dtype=np.float32)
                if idx == 1:  # stride 16
                    for bi in range(b):
                        sc[bi, 100 + bi, 0] = 0.92
                        bb[bi, 100 + bi] = [4.0, 4.0, 4.0, 4.0]
                outs[f"o{idx}"] = sc
                outs[f"o{idx + 3}"] = bb
                outs[f"o{idx + 6}"] = kp
            return outs

    backend = GpuFaceReIDBackend("a", "b", "c")
    backend._scrfd = _MockDynScrfd()  # type: ignore[assignment]
    imgs = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
    res = backend._detect_faces_scrfd_batch(imgs)
    assert len(res) == 3
    for boxes, scores, kps in res:
        assert boxes.shape == (1, 4)
        assert scores.shape == (1,) and scores[0] > 0.9
        assert kps.shape == (1, 5, 2)


def test_stereo_backend_depth_is_metric_at_any_eye_resolution() -> None:
    profile = StereoCameraProfile()  # calibrated at 1280x720, fx=960, baseline 65 mm
    true_depth_m = 1.25

    class _MockStereoRunner:
        input_names = ["left_image", "right_image"]

        def run(self, inputs):
            batch, _c, height, width = inputs["left_image"].shape
            # Disparity a real matcher sees for this camera once the eye is resized to the engine width
            disparity = profile.fx * (width / profile.eye_width) * profile.baseline_m / true_depth_m
            return {"disp": np.full((batch, 1, height, width), disparity, dtype=np.float32)}

    backend = GpuStereoDepthBackend("unused.engine", input_width=480, input_height=256)
    backend._runner = _MockStereoRunner()  # type: ignore[assignment]
    for width, height in ((640, 480), (1280, 720), (1920, 1080)):
        eye = np.zeros((height, width, 3), dtype=np.uint8)
        request = build_stereo_input(StereoFrame("r", 1, 0, 0, eye, eye), profile)
        depth = backend.infer_batch([request], 1)[0].depth_map_m
        assert np.allclose(depth, true_depth_m, atol=1e-3), (width, height, float(depth.mean()))
