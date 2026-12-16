"""Tests for DynamicMicroBatcher static TRT bucketing and multi-branch SharedGpuInferencePool."""

from __future__ import annotations

import asyncio
import time

import numpy as np

from vision_v3.config import GpuPoolConfig, StereoCameraProfile
from vision_v3.core.types import StereoFrame
from vision_v3.inference.backends import FakeDetPoseBackend, FakeFaceReIDBackend, FakeStereoDepthBackend
from vision_v3.inference.batcher import DynamicMicroBatcher, choose_bucket
from vision_v3.inference.pool import SharedGpuInferencePool


def test_choose_bucket_maps_to_smallest_valid_static_profile() -> None:
    buckets = (1, 4, 8, 16)
    assert choose_bucket(1, buckets) == 1
    assert choose_bucket(2, buckets) == 4
    assert choose_bucket(4, buckets) == 4
    assert choose_bucket(5, buckets) == 8
    assert choose_bucket(12, buckets) == 16


def test_dynamic_batcher_coalesces_concurrent_requests() -> None:
    seen_batches: list[tuple[int, int]] = []

    def fn(items: list[int], bucket: int) -> list[int]:
        seen_batches.append((len(items), bucket))
        time.sleep(0.005)
        return [x * 2 for x in items]

    batcher = DynamicMicroBatcher("double", fn, buckets=(1, 4, 8), max_wait_ms=15.0)
    try:
        async def run() -> list[int]:
            res = await asyncio.gather(*(batcher.submit(i) for i in range(6)))
            return [r.value for r in res]

        outputs = asyncio.run(run())
        assert outputs == [0, 2, 4, 6, 8, 10]
        # Concurrent requests must coalesce into fewer GPU calls than individual items
        assert len(seen_batches) < 6
        assert any(bucket in (4, 8) for _, bucket in seen_batches)
    finally:
        batcher.close()


def test_shared_gpu_pool_runs_detpose_and_stereo_in_parallel_threads() -> None:
    det_backend = FakeDetPoseBackend(simulated_base_ms=55.0)
    stereo_backend = FakeStereoDepthBackend(simulated_base_ms=55.0)
    face_backend = FakeFaceReIDBackend(simulated_base_ms=5.0)
    pool = SharedGpuInferencePool(
        GpuPoolConfig(),
        det_pose_backend=det_backend,
        face_reid_backend=face_backend,
        stereo_backend=stereo_backend,
    )
    try:
        img = np.full((240, 320, 3), 100, dtype=np.uint8)
        frame = StereoFrame(
            robot_id="robot_a",
            frame_id=1,
            device_ts_ms=1000,
            received_ts_ms=1005,
            left_bgr=img,
            right_bgr=img,
        )
        # Warm up threads once, then verify DetPose(55ms) || Stereo(55ms) + Face(5ms) finishes well under serial 115ms+
        asyncio.run(pool.infer_frame(frame, StereoCameraProfile(), run_stereo=True))
        t0 = time.perf_counter()
        out = asyncio.run(pool.infer_frame(frame, StereoCameraProfile(), run_stereo=True))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert len(out.det_pose.value.people) == 1
        assert out.stereo_depth is not None
        assert out.face_reid is not None
        assert wall_ms < 105.0
        assert pool.stats()["det_pose"]["total_items"] == 2
        assert pool.stats()["stereo_depth"]["total_items"] == 2
    finally:
        pool.close()
