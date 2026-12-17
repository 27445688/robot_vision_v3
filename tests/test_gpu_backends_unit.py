"""Offline unit tests for GPU fast-layer backend helpers and full-GPU 5090 config."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision_v3.config import load_server_config
from vision_v3.inference.gpu_backends import COCO91_LABELS, _l2_normalize, _nms_xyxy


def test_5090_full_gpu_config_strict_validation() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_server_config(root / "config/server.5090_full_gpu.json")
    assert cfg.gpu_pool.det_pose.backend == "tensorrt"
    assert cfg.gpu_pool.face_reid.backend == "tensorrt"
    assert cfg.gpu_pool.stereo_depth.backend == "tensorrt"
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
