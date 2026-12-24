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


def test_face_reid_gating_skips_identified_tracks_and_wakes_on_refresh_or_newcomer(tmp_path) -> None:
    from vision_v3.config import (
        AttentionThresholds,
        FaceReIDPoolConfig,
        GalleryConfig,
        HostCalibrationConfig,
        IdentityThresholds,
        LiveCalibrationStore,
        SemanticVlmConfig,
        ServerConfig,
        ServiceConfig,
    )
    from vision_v3.core.types import Box
    from vision_v3.inference.backends import DetPoseRawOutput, RawPersonDetPose
    from vision_v3.session.manager import SessionManager

    # Mutable detector script so we can inject a newcomer mid-stream
    boxes_mode = {"two": False}

    class ScriptedDetBackend(FakeDetPoseBackend):
        def infer_batch(self, images_bgr, bucket_size):
            outs = super().infer_batch(images_bgr, bucket_size)
            if boxes_mode["two"]:
                for out in outs:
                    out.people.append(
                        RawPersonDetPose(box=Box(10.0, 30.0, 95.0, 230.0), confidence=0.92, keypoints=None, track_id=2)
                    )
            return outs

    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool=GpuPoolConfig(face_reid=FaceReIDPoolConfig(identified_refresh_ms=1000)),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    cal = LiveCalibrationStore(
        HostCalibrationConfig(
            attention=AttentionThresholds(send_gaze_target=True),
            identity=IdentityThresholds(face_min_votes=2, face_vote_window=3),
        )
    )
    pool = SharedGpuInferencePool(srv.gpu_pool, det_pose_backend=ScriptedDetBackend())
    mgr = SessionManager(srv, calibration_store=cal, gpu_pool=pool)
    try:
        face_img = np.full((80, 80, 3), 120, dtype=np.uint8)
        mgr.gallery_manager.register(
            tenant_id="default", face_id="u1", name="张三", crops_bgr=[face_img, face_img]
        )

        img = np.full((240, 320, 3), 120, dtype=np.uint8)

        async def _run():
            sess = mgr.get_or_create("r_gate")
            # Frames 1 & 2 (t=1000, 1050): unknown -> MUST run FaceReID until 2 votes confirm 张三
            r1 = await sess.process_frame(StereoFrame("r_gate", 1, 1000, 1005, img, img))
            r2 = await sess.process_frame(StereoFrame("r_gate", 2, 1050, 1055, img, img))
            assert r1.snapshot.people[0].identity_state == "pending"
            assert r2.snapshot.people[0].name == "张三"
            assert r2.snapshot.people[0].identity_state == "identified"
            assert sess.state_snapshot()["face_reid_runs"] == 2
            assert sess.state_snapshot()["face_reid_skips"] == 0

            # Frames 3..5 (t=1100, 1150, 1200): stably identified within 1000ms -> MUST skip FaceReID
            # while keeping continuous face_bbox & legacy_face tracks via RTMW face68 (no v2 flicker)!
            for fid, ts in ((3, 1100), (4, 1150), (5, 1200)):
                res = await sess.process_frame(StereoFrame("r_gate", fid, ts, ts + 5, img, img))
                assert res.snapshot.people[0].name == "张三"
                assert res.snapshot.people[0].identity_state == "identified"
                assert res.snapshot.people[0].face is not None
                assert len(res.compat_v2["legacy_face"]["tracks"]) == 1
                assert res.compat_v2["vision_people"]["people"][0]["face_bbox"] is not None
            assert sess.state_snapshot()["face_reid_runs"] == 2
            assert sess.state_snapshot()["face_reid_skips"] == 3

            # Frame 6 (t=2100): >= 1000ms since last run -> periodic refresh triggers FaceReID!
            r6 = await sess.process_frame(StereoFrame("r_gate", 6, 2100, 2105, img, img))
            assert r6.snapshot.people[0].name == "张三"
            assert sess.state_snapshot()["face_reid_runs"] == 3
            assert sess.state_snapshot()["face_reid_skips"] == 3

            # Frame 7 (t=2150): newcomer enters inside refresh window -> wakes FaceReID immediately!
            boxes_mode["two"] = True
            r7 = await sess.process_frame(StereoFrame("r_gate", 7, 2150, 2155, img, img))
            assert len(r7.snapshot.people) == 2
            assert sess.state_snapshot()["face_reid_runs"] == 4
            assert sess.state_snapshot()["face_reid_skips"] == 3

        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_async_stereo_and_frame_semantic_decoupling_never_blocks_fast_loop(tmp_path) -> None:
    from vision_v3.config import (
        GalleryConfig,
        LiveCalibrationStore,
        SemanticVlmConfig,
        ServerConfig,
        ServiceConfig,
        StereoDepthPoolConfig,
    )
    from vision_v3.semantic.service import UnifiedSemanticService
    from vision_v3.semantic.vlm_client import FakeVlmClient
    from vision_v3.session.manager import SessionManager

    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool=GpuPoolConfig(
            stereo_depth=StereoDepthPoolConfig(target_hz=4.0, async_stereo=True),
        ),
        semantic_vlm=SemanticVlmConfig(provider="fake", async_frame_semantic=True),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    slow_sem = UnifiedSemanticService(srv.semantic_vlm, client=FakeVlmClient(simulated_ms=65.0))
    mgr = SessionManager(srv, calibration_store=LiveCalibrationStore(), semantic_service=slow_sem)
    try:
        img = np.full((240, 320, 3), 120, dtype=np.uint8)

        async def _run():
            sess = mgr.get_or_create("r_async")
            # Frame 1 (ts=2000 >= min_event_interval_ms): sync stereo gives immediate 3D depth,
            # while 65ms scene_change semantic runs async in background (semantic_ms==0, non-blocking)
            t0 = time.perf_counter()
            r1 = await sess.process_frame(StereoFrame("r_async", 1, 2000, 2005, img, img))
            assert (time.perf_counter() - t0) * 1000.0 < 55.0
            assert r1.snapshot.depth_map_m is not None
            assert r1.feedback is None
            assert r1.clock_record["stages"]["semantic_ms"] == 0.0

            # Frame 2 (after stereo interval >= 250ms): schedules background stereo without blocking
            r2 = await sess.process_frame(StereoFrame("r_async", 2, 2300, 2305, img, img))
            assert r2.snapshot.depth_map_m is not None
            await asyncio.sleep(0.12)
            assert sess.state_snapshot()["latest_feedback"] is not None
            assert mgr.gpu_pool.stats()["stereo_depth"]["total_items"] == 2

            # Frame 3: drains completed async semantic feedback once into result.feedback & visualllm_v2
            r3 = await sess.process_frame(StereoFrame("r_async", 3, 2360, 2365, img, img))
            assert r3.feedback is not None
            assert "visualllm_v2" in r3.compat_v2
            assert mgr.clock_recorder.summary()["semantic_ms"]["max_ms"] >= 30.0

            # Frame 4 (simulating embedded clock reset ts=100 < last_stereo_ms): stereo still refreshes
            # and drained feedback is not re-emitted twice
            r4 = await sess.process_frame(StereoFrame("r_async", 4, 100, 105, img, img))
            assert r4.feedback is None
            await asyncio.sleep(0.05)
            assert mgr.gpu_pool.stats()["stereo_depth"]["total_items"] == 3
            assert mgr.remove("r_async") is True

        asyncio.run(_run())
    finally:
        asyncio.run(mgr.aclose())


def test_stereo_fx_follows_the_received_eye_resolution(tmp_path) -> None:
    from vision_v3.config import (
        GalleryConfig,
        SemanticVlmConfig,
        ServerConfig,
        ServiceConfig,
        StereoDepthPoolConfig,
    )
    from vision_v3.session.manager import SessionManager

    seen_fx: list[float] = []

    class SpyStereoBackend(FakeStereoDepthBackend):
        def infer_batch(self, items, bucket_size):
            seen_fx.extend(item.fx for item in items)
            return super().infer_batch(items, bucket_size)

    srv = ServerConfig(
        service=ServiceConfig(clock_log_path=None),
        gpu_pool=GpuPoolConfig(stereo_depth=StereoDepthPoolConfig(target_hz=4.0, async_stereo=True)),
        semantic_vlm=SemanticVlmConfig(provider="fake"),
        gallery=GalleryConfig(root=str(tmp_path / "gal"), state_root=str(tmp_path / "state")),
    )
    pool = SharedGpuInferencePool(srv.gpu_pool, stereo_backend=SpyStereoBackend())
    mgr = SessionManager(srv, gpu_pool=pool)
    try:
        profile = mgr.robot_registry.profile_for("r_fx").stereo
        assert (profile.eye_width, profile.fx) == (1280, 960.0)

        async def _run():
            sess = mgr.get_or_create("r_fx")
            for frame_id, ts, (w, h) in ((1, 1000, (640, 480)), (2, 1500, (640, 480)), (3, 2000, (1280, 720))):
                eye = np.zeros((h, w, 3), dtype=np.uint8)
                await sess.process_frame(StereoFrame("r_fx", frame_id, ts, ts + 5, eye, eye))
                if sess._stereo_inflight is not None:
                    await sess._stereo_inflight

        asyncio.run(_run())
        # Frame 1 goes through the synchronous path, frames 2 and 3 through the background refresh
        assert seen_fx == [480.0, 480.0, 960.0]
    finally:
        mgr.close()
