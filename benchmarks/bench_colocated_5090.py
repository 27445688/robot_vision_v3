"""Co-located RTX 5090 32GB stress benchmark: Real TensorRT Fast Layer + Live Qwen4-35B-A3B.

Runs N concurrent desktop robots (default 8 and 10) streaming calibrated Side-by-Side stereo frames
through the real SharedGpuInferencePool (RF-DETR + RTMW-133 + SCRFD + ArcFace + OSNet +
Fast-FoundationStereo) while simultaneously firing event/ASR-driven slow-layer requests to the
live Qwen4-35B-A3B OpenAI server on the exact same GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from benchmarks.bench_qwen4_live import ResourceMonitor, _percentile, _sample_gpu, _sample_ram_gib
from vision_v3.config import GalleryConfig, LiveCalibrationStore, load_server_config
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry
from vision_v3.core.types import StereoFrame
from vision_v3.session.manager import SessionManager


def _make_stereo_pair(bgr: np.ndarray, shift_px: int = 20, relief_px: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a rectified right-eye image with base ``shift_px`` plus smooth 3D face/body relief.

    A purely uniform shift creates a flat 2D photo plane (depth_std ~ 0.002m), which is rightly
    rejected by stereo 3D anti-spoofing liveness. Adding realistic 3D head/torso disparity curvature
    (~3.5px relief) preserves ~2.0m mean depth while testing genuine live 3D stereo tracking.
    """
    hh, ww = bgr.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    disp = float(shift_px) + float(relief_px) * (
        np.exp(-(((xx - ww * 0.34) / (ww * 0.08)) ** 2 + ((yy - hh * 0.28) / (hh * 0.14)) ** 2))
        + np.exp(-(((xx - ww * 0.68) / (ww * 0.08)) ** 2 + ((yy - hh * 0.35) / (hh * 0.14)) ** 2))
    )
    map_x = np.clip(xx + disp, 0.0, float(ww - 1)).astype(np.float32)
    right = cv2.remap(bgr, map_x, yy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return bgr.copy(), right


async def _run_level(
    mgr: SessionManager,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    *,
    num_robots: int,
    frames_per_robot: int,
    asr_every_n_frames: int,
    target_frame_interval_s: float,
    spread_asr: bool = False,
) -> dict[str, Any]:
    fast_e2e_ms: list[float] = []
    fast_infer_ms: list[float] = []
    vlm_e2e_ms: list[float] = []
    vlm_ok = 0
    vlm_total = 0
    vlm_bound_ok = 0
    people_counts: list[int] = []
    identified_hits = 0
    depth_samples: list[float] = []
    detected_objects: set[str] = set()
    sample_feedback: dict[str, Any] | None = None

    mon = ResourceMonitor(interval_s=0.15)
    mon.start()
    t_wall0 = time.perf_counter()

    async def _fire_asr(sess: Any, rid: str, f: int, ts: int) -> None:
        nonlocal vlm_ok, vlm_total, vlm_bound_ok, sample_feedback
        vlm_total += 1
        tv0 = time.perf_counter()
        fb = await sess.handle_asr(
            AsrEvent(
                robot_id=rid,
                utterance_id=f"utt_{rid}_{f}",
                text="你看看我手里这个杯子是什么颜色的？",
                is_final=True,
                ts_ms=ts + 15,
            )
        )
        v_ms = round((time.perf_counter() - tv0) * 1000.0, 2)
        if fb is not None and fb.timings_ms.get("vlm_ms", 0.0) > 0:
            vlm_ok += 1
            vlm_e2e_ms.append(v_ms)
            if any(name in fb.semantic_answer + fb.scene_summary for name in ("（张三）", "（李四）")):
                vlm_bound_ok += 1
            if sample_feedback is None:
                sample_feedback = {
                    "semantic_answer": fb.semantic_answer,
                    "scene_summary": fb.scene_summary,
                    "emotion": fb.emotion,
                    "emotion_intensity": fb.emotion_intensity,
                    "person_emotions": fb.person_emotions,
                    "timings_ms": fb.timings_ms,
                }

    asr_tasks: list[asyncio.Task[None]] = []

    async def drive_robot(idx: int) -> None:
        nonlocal identified_hits
        rid = f"l{num_robots}_robot_{idx:02d}"
        sess = mgr.get_or_create(rid)
        base_ts = int(time.time() * 1000) + idx * 17
        asr_offset = idx * asr_every_n_frames // num_robots if spread_asr else 0
        for f in range(frames_per_robot):
            tf0 = time.perf_counter()
            ts = base_ts + f * 66
            sess.update_telemetry(
                EmbeddedTelemetry(
                    robot_id=rid,
                    device_ts_ms=ts,
                    neck_yaw_deg=0.0,
                    doa_deg=14.0,
                    doa_confidence=0.92,
                    vad_active=(f % asr_every_n_frames == 0),
                )
            )
            frame = StereoFrame(
                robot_id=rid,
                frame_id=f + 1,
                device_ts_ms=ts,
                received_ts_ms=ts + 8,
                left_bgr=left_bgr,
                right_bgr=right_bgr,
            )
            step = await sess.process_frame(frame)
            dt_ms = (time.perf_counter() - tf0) * 1000.0
            fast_e2e_ms.append(round(dt_ms, 2))
            fast_infer_ms.append(float(step.snapshot.timings_ms.get("fast_infer_ms", 0.0)))
            people_counts.append(len(step.snapshot.people))
            for p in step.snapshot.people:
                if p.identity_state == "identified" and p.name in {"张三", "李四"}:
                    identified_hits += 1
                if p.distance_m is not None:
                    depth_samples.append(float(p.distance_m))
            for obj in step.snapshot.objects:
                detected_objects.add(obj.label)

            # Decoupled slow-layer ASR task (never blocks fast-layer frame loop!)
            if f > 0 and (f + asr_offset) % asr_every_n_frames == 0:
                asr_tasks.append(asyncio.create_task(_fire_asr(sess, rid, f, ts)))

            if target_frame_interval_s > 0:
                rem = target_frame_interval_s - (time.perf_counter() - tf0)
                if rem > 0:
                    await asyncio.sleep(rem)

    await asyncio.gather(*(drive_robot(i) for i in range(num_robots)))
    fast_elapsed_s = time.perf_counter() - t_wall0
    if asr_tasks:
        await asyncio.gather(*asr_tasks)
    elapsed_s = time.perf_counter() - t_wall0
    face_reid_runs = 0
    face_reid_skips = 0
    for i in range(num_robots):
        rid = f"l{num_robots}_robot_{i:02d}"
        snap = mgr.get_or_create(rid).state_snapshot()
        face_reid_runs += int(snap.get("face_reid_runs", 0))
        face_reid_skips += int(snap.get("face_reid_skips", 0))
        mgr.remove(rid)
    res = mon.stop()

    total_frames = num_robots * frames_per_robot
    return {
        "num_robots": num_robots,
        "frames_per_robot": frames_per_robot,
        "total_frames": total_frames,
        "fast_elapsed_s": round(fast_elapsed_s, 3),
        "elapsed_s": round(elapsed_s, 3),
        "fast_layer": {
            "aggregate_fps": round(total_frames / max(fast_elapsed_s, 1e-6), 2),
            "per_robot_fps": round(total_frames / max(fast_elapsed_s * num_robots, 1e-6), 2),
            "frame_e2e_ms": {
                "p50": _percentile(fast_e2e_ms, 50),
                "p95": _percentile(fast_e2e_ms, 95),
                "p99": _percentile(fast_e2e_ms, 99),
            },
            "gpu_infer_ms": {
                "p50": _percentile(fast_infer_ms, 50),
                "p95": _percentile(fast_infer_ms, 95),
            },
            "avg_people_detected": round(sum(people_counts) / max(len(people_counts), 1), 2),
            "identified_person_hits": identified_hits,
            "face_reid_runs": face_reid_runs,
            "face_reid_skips": face_reid_skips,
            "face_reid_skip_rate": round(face_reid_skips / max(face_reid_runs + face_reid_skips, 1), 4),
            "stereo_depth_median_m": round(float(np.median(depth_samples)), 3) if depth_samples else None,
            "detected_objects": sorted(detected_objects),
            "pool_stats": mgr.gpu_pool.stats(),
        },
        "slow_layer_qwen4": {
            "requests": vlm_total,
            "succeeded": vlm_ok,
            "effective_qps": round(vlm_ok / max(elapsed_s, 1e-6), 2),
            "e2e_ms": {
                "p50": _percentile(vlm_e2e_ms, 50),
                "p95": _percentile(vlm_e2e_ms, 95),
            },
            "local_name_bind_rate": round(vlm_bound_ok / max(vlm_ok, 1), 4),
            "sample_feedback": sample_feedback,
        },
        "resources": res,
    }


async def run_colocated_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    vram_before = _sample_gpu()
    ram_before = _sample_ram_gib()

    img_bgr = cv2.imread(str(args.image))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read test image: {args.image}")
    left_bgr, right_bgr = _make_stereo_pair(img_bgr, shift_px=20)

    with tempfile.TemporaryDirectory() as tmp:
        srv = load_server_config(args.server_config)
        srv = srv.model_copy(
            update={
                "service": srv.service.model_copy(update={"clock_log_path": None}),
                "gallery": GalleryConfig(root=str(Path(tmp) / "gal"), state_root=str(Path(tmp) / "state")),
            }
        )
        cal_store = LiveCalibrationStore()
        # Allow quick 1-vote identification in short benchmark bursts
        cal_store.patch({"identity": {"face_min_votes": 1, "face_vote_window": 3}})
        mgr = SessionManager(srv, calibration_store=cal_store)
        try:
            # Preflight live Qwen4 slow layer
            vlm_health = await mgr.semantic_service.health_check(timeout_s=5.0)
            if not vlm_health["ok"]:
                raise RuntimeError(f"Live Qwen4 health_check failed: {vlm_health}")

            # Warm-load all 3 fast-layer GPU branches & register real faces via ArcFace
            h, w = left_bgr.shape[:2]
            crop_p1 = left_bgr[int(h * 0.10) : int(h * 0.45), int(w * 0.24) : int(w * 0.48)]
            crop_p2 = left_bgr[int(h * 0.20) : int(h * 0.50), int(w * 0.58) : int(w * 0.78)]
            reg1 = mgr.gallery_manager.register(tenant_id="default", face_id="user_01", name="张三", crops_bgr=[crop_p1])
            reg2 = mgr.gallery_manager.register(tenant_id="default", face_id="user_02", name="李四", crops_bgr=[crop_p2])

            # Warmup 2 frames through all 3 GPU branches
            warm_sess = mgr.get_or_create("warmup_robot")
            for wf in range(2):
                await warm_sess.process_frame(
                    StereoFrame("warmup_robot", wf + 1, 1000 + wf * 200, 1005 + wf * 200, left_bgr, right_bgr)
                )
            mgr.remove("warmup_robot")

            vram_loaded = _sample_gpu()
            ram_loaded = _sample_ram_gib()
            print(
                f"[LOADED] Qwen4_only={vram_before['vram_used_mib']:.0f}MiB -> "
                f"Co-located(Qwen4+6_TRT_Engines)={vram_loaded['vram_used_mib']:.0f}MiB "
                f"(+{vram_loaded['vram_used_mib'] - vram_before['vram_used_mib']:.0f}MiB fast-layer, "
                f"free={vram_loaded['vram_total_mib'] - vram_loaded['vram_used_mib']:.0f}MiB)",
                flush=True,
            )

            levels: list[dict[str, Any]] = []
            for n_rob in args.robots:
                lv = await _run_level(
                    mgr,
                    left_bgr,
                    right_bgr,
                    num_robots=n_rob,
                    frames_per_robot=args.frames,
                    asr_every_n_frames=args.asr_every,
                    target_frame_interval_s=args.frame_interval,
                    spread_asr=args.spread_asr,
                )
                levels.append(lv)
                fl = lv["fast_layer"]
                sl = lv["slow_layer_qwen4"]
                rs = lv["resources"]
                print(
                    f"[robots={n_rob:2d}] FastFPS={fl['aggregate_fps']:5.1f} ({fl['per_robot_fps']:.1f}/robot) "
                    f"FastInfer(p50/p95)={fl['gpu_infer_ms']['p50']}/{fl['gpu_infer_ms']['p95']}ms "
                    f"FaceSkip={fl['face_reid_skip_rate']*100:.0f}% "
                    f"People={fl['avg_people_detected']} Depth={fl['stereo_depth_median_m']}m "
                    f"Qwen4={sl['succeeded']}/{sl['requests']} ({sl['effective_qps']} QPS, E2E p50/p95={sl['e2e_ms']['p50']}/{sl['e2e_ms']['p95']}ms, Bind={sl['local_name_bind_rate']*100:.0f}%) "
                    f"VRAM_peak={rs['vram_peak_mib']:.0f}MiB (free={rs['vram_free_min_mib']:.0f}MiB) GPU_avg={rs['gpu_util_avg_pct']}%",
                    flush=True,
                )

            report = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "server_config": str(args.server_config),
                "vlm_health": vlm_health,
                "gallery_registered": [reg1, reg2],
                "vram_qwen4_only_mib": vram_before["vram_used_mib"],
                "vram_after_fast_load_mib": vram_loaded["vram_used_mib"],
                "fast_layer_vram_delta_mib": round(vram_loaded["vram_used_mib"] - vram_before["vram_used_mib"], 1),
                "ram_before_gib": ram_before[0],
                "ram_after_load_gib": ram_loaded[0],
                "levels": levels,
            }
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return report
        finally:
            await mgr.aclose()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Co-located RTX 5090 Fast TensorRT + Slow Qwen4 stress benchmark")
    p.add_argument("--server-config", default="config/server.5090_full_gpu.json")
    p.add_argument("--image", default="benchmarks/assets/desktop_two_people.jpg")
    p.add_argument("--robots", default="4,8,10")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--asr-every", type=int, default=8)
    p.add_argument("--spread-asr", action="store_true", help="Robots ask in turn instead of all in the same instant")
    p.add_argument("--frame-interval", type=float, default=0.0, help="Optional pacing per robot frame (0 = max throughput)")
    p.add_argument("--output", default="benchmarks/results/bench_colocated_5090.json")
    ns = p.parse_args(argv)
    ns.robots = [int(x.strip()) for x in str(ns.robots).split(",") if x.strip()]
    asyncio.run(run_colocated_benchmark(ns))
    print(f"Saved co-located benchmark -> {ns.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
