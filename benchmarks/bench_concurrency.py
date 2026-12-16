"""Offline multi-robot concurrency & 6-stage latency benchmark (inspired by Freefall's BENCHMARKS).

Simulates N concurrent desktop robots streaming Side-by-Side stereo frames + DOA + ASR
through the real DynamicMicroBatcher, SharedGpuInferencePool, 3D geometry, 5-state
attention engine, and ClockRecorder without requiring a physical GPU or network.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from vision_v3.config import GalleryConfig, GpuPoolConfig, SemanticVlmConfig, ServerConfig, ServiceConfig
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry
from vision_v3.core.types import StereoFrame
from vision_v3.inference.backends import FakeDetPoseBackend, FakeFaceReIDBackend, FakeStereoDepthBackend
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.vlm_client import FakeVlmClient
from vision_v3.session.manager import SessionManager


async def run_benchmark(*, num_robots: int = 16, frames_per_robot: int = 12) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        srv = ServerConfig(
            service=ServiceConfig(max_concurrent_robots=max(32, num_robots + 4), clock_log_path=None),
            gpu_pool=GpuPoolConfig(),
            semantic_vlm=SemanticVlmConfig(provider="fake"),
            gallery=GalleryConfig(root=str(tmp_path / "galleries"), state_root=str(tmp_path / "state")),
        )
        # Simulate realistic RTX 4090 FP16 batching curve: fixed launch overhead + tiny per-item delta
        pool = SharedGpuInferencePool(
            srv.gpu_pool,
            det_pose_backend=FakeDetPoseBackend(simulated_base_ms=2.5, simulated_per_item_ms=0.6),
            face_reid_backend=FakeFaceReIDBackend(simulated_base_ms=1.5, simulated_per_item_ms=0.35),
            stereo_backend=FakeStereoDepthBackend(simulated_base_ms=3.0, simulated_per_item_ms=0.7),
        )
        sem = UnifiedSemanticService(srv.semantic_vlm, client=FakeVlmClient(simulated_ms=8.0))
        mgr = SessionManager(srv, gpu_pool=pool, semantic_service=sem)

        left = np.full((480, 640, 3), 120, dtype=np.uint8)
        right = np.full((480, 640, 3), 120, dtype=np.uint8)

        async def drive_robot(idx: int) -> int:
            rid = f"robot_{idx:02d}"
            sess = mgr.get_or_create(rid)
            base_ts = int(time.time() * 1000)
            for f in range(frames_per_robot):
                ts = base_ts + f * 66
                sess.update_telemetry(
                    EmbeddedTelemetry(
                        robot_id=rid,
                        device_ts_ms=ts,
                        neck_yaw_deg=0.0,
                        doa_deg=2.0,
                        doa_confidence=0.9,
                        vad_active=(f == frames_per_robot // 2),
                    )
                )
                frame = StereoFrame(
                    robot_id=rid,
                    frame_id=f + 1,
                    device_ts_ms=ts,
                    received_ts_ms=ts + 12,
                    left_bgr=left,
                    right_bgr=right,
                )
                await sess.process_frame(frame)
                if f == frames_per_robot // 2:
                    await sess.handle_asr(
                        AsrEvent(
                            robot_id=rid,
                            utterance_id=f"utt_{rid}_{f}",
                            text="你看看我手里拿的这个好看吗",
                            is_final=True,
                            ts_ms=ts + 20,
                        )
                    )
            return frames_per_robot

        t0 = time.perf_counter()
        try:
            counts = await asyncio.gather(*(drive_robot(i) for i in range(num_robots)))
            elapsed_s = time.perf_counter() - t0
            total_frames = sum(counts)
            return {
                "num_robots": num_robots,
                "frames_per_robot": frames_per_robot,
                "total_frames": total_frames,
                "elapsed_s": round(elapsed_s, 3),
                "aggregate_fps": round(total_frames / max(elapsed_s, 1e-6), 2),
                "gpu_pool": pool.stats(),
                "clock_summary": mgr.clock_recorder.summary(),
            }
        finally:
            mgr.close()


if __name__ == "__main__":
    import json

    print(json.dumps(asyncio.run(run_benchmark()), ensure_ascii=False, indent=2))
