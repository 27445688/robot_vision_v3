"""Live multi-robot concurrency benchmark for local Qwen4 / Qwen3.5 OpenAI-compatible VLM server.

Sends real 768px Set-of-Mark ([P1][P2]) JPEG frames + SYSTEM_PROMPT_V3 + realistic desktop
ASR / wave / micro-expression prompts at 1 / 4 / 8 / 16 concurrency using OpenAI native SSE
streaming (``stream=True``) to measure true TTFT, end-to-end latency, aggregate QPS, VRAM/RAM
peaks, strict JSON compliance, local ``【1】 -> （姓名）`` binding accuracy, and ``person_emotions``
completeness.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import math
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from vision_v3.config import SemanticVlmConfig
from vision_v3.contracts.messages import AsrEvent, VisionDirective
from vision_v3.core.types import Box, HeadPose, Person3D, StereoFrame, Vec3, WorldSnapshot
from vision_v3.semantic.marks import Mark, bind_names, choose_marks, draw_marks
from vision_v3.semantic.service import SYSTEM_PROMPT_V3, UnifiedSemanticService, read_emotion
from vision_v3.semantic.vlm_client import OpenAICompatVlmClient, _try_parse_json

REQUIRED_FIELDS = ("scene_summary", "emotion", "person_emotions")  # semantic_answer depends on the scenario


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _sample_ram_gib() -> tuple[float, float, float]:
    """Return (used_gib, total_gib, avail_gib) on Windows (or zeros if unavailable)."""
    try:
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        total = st.ullTotalPhys / (1024.0**3)
        avail = st.ullAvailPhys / (1024.0**3)
        return round(total - avail, 2), round(total, 2), round(avail, 2)
    except Exception:
        return 0.0, 0.0, 0.0


def _sample_gpu() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "vram_used_mib": float(parts[0]),
            "vram_total_mib": float(parts[1]),
            "gpu_util_pct": float(parts[2]),
            "power_w": float(parts[3]),
        }
    except Exception:
        return {"vram_used_mib": 0.0, "vram_total_mib": 0.0, "gpu_util_pct": 0.0, "power_w": 0.0}


class ResourceMonitor:
    """Background daemon polling VRAM, GPU util, and host RAM during a benchmark level."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def _run(self) -> None:
        while not self._stop.is_set():
            gpu = _sample_gpu()
            ram_used, ram_total, ram_avail = _sample_ram_gib()
            self.samples.append(
                {
                    **gpu,
                    "ram_used_gib": ram_used,
                    "ram_total_gib": ram_total,
                    "ram_avail_gib": ram_avail,
                }
            )
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples:
            gpu = _sample_gpu()
            ram_used, ram_total, ram_avail = _sample_ram_gib()
            self.samples.append({**gpu, "ram_used_gib": ram_used, "ram_total_gib": ram_total, "ram_avail_gib": ram_avail})
        vram_used = [s["vram_used_mib"] for s in self.samples]
        vram_total = self.samples[0]["vram_total_mib"]
        gpu_util = [s["gpu_util_pct"] for s in self.samples]
        power_w = [s["power_w"] for s in self.samples]
        ram_used = [s["ram_used_gib"] for s in self.samples]
        ram_total = self.samples[0]["ram_total_gib"]
        ram_avail = [s["ram_avail_gib"] for s in self.samples]
        peak_vram = max(vram_used)
        return {
            "samples": len(self.samples),
            "vram_peak_mib": round(peak_vram, 1),
            "vram_total_mib": round(vram_total, 1),
            "vram_free_min_mib": round(max(0.0, vram_total - peak_vram), 1),
            "fast_layer_6gb_headroom_ok": bool((vram_total - peak_vram) >= 6144.0),
            "gpu_util_avg_pct": round(sum(gpu_util) / len(gpu_util), 1),
            "gpu_util_max_pct": round(max(gpu_util), 1),
            "power_max_w": round(max(power_w), 1),
            "ram_used_peak_gib": round(max(ram_used), 2),
            "ram_total_gib": round(ram_total, 2),
            "ram_avail_min_gib": round(min(ram_avail), 2),
        }


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 2)


def _load_or_build_test_scene(image_path: Path) -> tuple[np.ndarray, list[Mark], WorldSnapshot]:
    if image_path.exists():
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            long_edge = max(rgb.width, rgb.height)
            if long_edge > 768:
                scale = 768.0 / long_edge
                rgb = rgb.resize((round(rgb.width * scale), round(rgb.height * scale)), Image.Resampling.BILINEAR)
            arr_rgb = np.asarray(rgb, dtype=np.uint8)
    else:
        # Clean synthetic fallback desktop scene with two distinct silhouettes
        img = Image.new("RGB", (768, 512), (218, 212, 202))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 380, 768, 512], fill=(155, 118, 84))  # wooden desk
        d.ellipse([120, 120, 260, 270], fill=(228, 186, 152))  # P1 head
        d.rectangle([80, 265, 310, 460], fill=(64, 96, 138))  # P1 torso
        d.rectangle([240, 355, 295, 420], fill=(120, 195, 235))  # light blue mug
        d.ellipse([480, 135, 610, 275], fill=(234, 194, 166))  # P2 head
        d.rectangle([450, 270, 650, 455], fill=(140, 86, 98))  # P2 torso
        arr_rgb = np.asarray(img, dtype=np.uint8)

    h, w = arr_rgb.shape[:2]
    bgr = arr_rgb[:, :, ::-1].copy()

    # Define two realistic desktop people P1 (left, ~0.9m) and P2 (right, ~1.45m)
    p1 = Person3D(
        person_id="person_1",
        body_track_id=1,
        body_box=Box(int(w * 0.08), int(h * 0.09), int(w * 0.52), int(h * 0.84)),
        confidence=0.96,
        position_3d=Vec3(-0.28, 0.0, 0.90),
        body_azimuth_deg=17.0,
        head_pose=HeadPose(4.0, 0.0, 0.0, True, 0.95),
        gestures=["waving"],
        held_objects=["cup"],
        name="张三",
        identity_state="identified",
        identity_confidence=0.93,
    )
    p2 = Person3D(
        person_id="person_2",
        body_track_id=2,
        body_box=Box(int(w * 0.54), int(h * 0.21), int(w * 0.87), int(h * 0.77)),
        confidence=0.94,
        position_3d=Vec3(0.38, 0.0, 1.45),
        body_azimuth_deg=-15.0,
        head_pose=HeadPose(18.0, 0.0, 0.0, True, 0.91),
        name="李四",
        identity_state="identified",
        identity_confidence=0.90,
    )
    marks = choose_marks([p1, p2], w, h, limit=6, only_identified=False)
    marked_bgr = draw_marks(bgr, marks)
    return marked_bgr, marks, WorldSnapshot("bench", StereoFrame("bench", 1, 0, 0, bgr), people=[p1, p2])


@dataclass(frozen=True)
class Scenario:
    name: str
    user_prompt: str
    answered: bool  # whether semantic_answer has to contain something, or has to stay empty


def _build_scenarios(snapshot: WorldSnapshot, marks: list[Mark]) -> list[Scenario]:
    """Every reason to look, in the words the service really sends."""
    service = UnifiedSemanticService(SemanticVlmConfig(provider="fake"))

    def scenario(name: str, answered: bool, *, said: str = "", asked: str = "", event: str = "") -> Scenario:
        prompt = service._build_user_prompt(
            snapshot,
            marks,
            asr=AsrEvent(robot_id="bench", utterance_id=name, text=said) if said else None,
            directive=(
                VisionDirective(robot_id="bench", request_id=name, action="ask_vision", question=asked)
                if asked
                else None
            ),
            active_speaker=snapshot.people[0] if said else None,
            events=[event] if event else [],
        )
        return Scenario(name, prompt, answered)

    return [
        scenario("asr_cup", True, said="你看看我手里拿的这个杯子是什么颜色的，好看吗？"),
        scenario("person_waving", True, event="person_waving:person_1"),
        scenario("ask_vision", True, asked="请分析画面中每位人物当前的表情与状态。"),
        scenario("asr_small_talk", False, said="今天上班好累啊"),
        scenario("asr_two_people", True, said="我们两个人现在谁在挥手，谁看起来更专注？"),
        scenario("person_entered", True, event="person_entered:person_2"),
        scenario("refresh", False),
    ]


def _vary_frame_for_robot(base_bgr: np.ndarray, request_idx: int) -> np.ndarray:
    """Stamp a tiny 4x4 frame nonce in bottom-right corner so each robot request runs real ViT encoding."""
    arr = base_bgr.copy()
    arr[-6:, -6:, 0] = (request_idx * 37) % 251
    arr[-6:, -6:, 1] = (request_idx * 73 + 19) % 251
    arr[-6:, -6:, 2] = (request_idx * 113 + 41) % 251
    return arr


@dataclass
class RequestOutcome:
    scenario: str
    ok: bool
    latency_ms: float
    ttft_ms: float | None
    strict_json: bool
    parsed_json: bool
    zero_think: bool
    all_fields_ok: bool
    answer_ok: bool
    name_bind_ok: bool
    person_emotions_complete: bool
    emotions: dict[str, str]
    bound_answer: str
    bound_summary: str
    raw_text: str
    error: str | None = None


async def _run_one(
    client: OpenAICompatVlmClient,
    base_bgr: np.ndarray,
    marks: list[Mark],
    scenarios: list[Scenario],
    req_idx: int,
    *,
    unique_frames: bool,
    stream: bool,
) -> RequestOutcome:
    scenario = scenarios[req_idx % len(scenarios)]
    frame = _vary_frame_for_robot(base_bgr, req_idx) if unique_frames else base_bgr
    try:
        resp = await client.analyze(
            frame,
            system_prompt=SYSTEM_PROMPT_V3,
            user_prompt=scenario.user_prompt,
            stream=stream,
        )
        raw = resp.text
        zero_think = "<think>" not in raw and "</think>" not in raw
        strict_obj: dict[str, Any] | None = None
        try:
            loaded = json.loads(raw.strip())
            if isinstance(loaded, dict):
                strict_obj = loaded
        except Exception:
            strict_obj = None
        strict_json = strict_obj is not None
        parsed = strict_obj or resp.structured or _try_parse_json(raw)
        parsed_json = parsed is not None
        all_fields_ok = bool(parsed and "semantic_answer" in parsed and all(parsed.get(k) for k in REQUIRED_FIELDS))
        answer_ok = parsed_json and bool(str(parsed.get("semantic_answer") or "").strip()) == scenario.answered

        # A direct answer ("浅蓝色的") rarely mentions anybody; the description is where people appear
        bound_answer, named_in_answer = bind_names(str((parsed or {}).get("semantic_answer") or ""), marks)
        bound_summary, named_in_summary = bind_names(str((parsed or {}).get("scene_summary") or ""), marks)
        name_bind_ok = bool(named_in_answer | named_in_summary)

        # Everybody needs one of the known emotions and, unless it is "neutral", an intensity
        pe = (parsed or {}).get("person_emotions")
        emotions = {tag: str(pe.get(tag, "")) for tag in ("P1", "P2")} if isinstance(pe, dict) else {}
        read = [read_emotion(written) for written in emotions.values()]
        pe_ok = bool(read) and all(emotion == "neutral" or (emotion and intensity) for emotion, intensity in read)

        return RequestOutcome(
            scenario=scenario.name,
            ok=True,
            latency_ms=resp.latency_ms,
            ttft_ms=resp.ttft_ms,
            strict_json=strict_json,
            parsed_json=parsed_json,
            zero_think=zero_think,
            all_fields_ok=all_fields_ok,
            answer_ok=answer_ok,
            name_bind_ok=name_bind_ok,
            person_emotions_complete=pe_ok,
            emotions=emotions,
            bound_answer=bound_answer,
            bound_summary=bound_summary,
            raw_text=raw,
        )
    except Exception as exc:
        return RequestOutcome(
            scenario=scenario.name,
            ok=False,
            latency_ms=0.0,
            ttft_ms=None,
            strict_json=False,
            parsed_json=False,
            zero_think=False,
            all_fields_ok=False,
            answer_ok=False,
            name_bind_ok=False,
            person_emotions_complete=False,
            emotions={},
            bound_answer="",
            bound_summary="",
            raw_text="",
            error=f"{type(exc).__name__}: {exc}",
        )


async def run_live_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    cfg = SemanticVlmConfig(
        provider="llama_cpp",
        base_url=args.base_url,
        model=args.model,
        timeout_s=args.timeout,
        max_image_edge=768,
        jpeg_quality=78,
        max_concurrency=max(32, max(args.concurrencies) + 4),
        max_tokens=args.max_tokens,
        temperature=0.0,
        enable_thinking=False,
        response_format_json=not args.no_response_format,
        stream=args.stream,
        use_httpx=True,
        extra_body={"cache_prompt": True},
        fallback_provider=None,
        fallback_base_url=None,
        fallback_model=None,
    )
    client = OpenAICompatVlmClient(cfg)
    base_bgr, marks, snapshot = _load_or_build_test_scene(Path(args.image))
    scenarios = _build_scenarios(snapshot, marks)

    # Save the exact marked 768px image used for inspection
    marked_preview = Path(args.output).parent / "marked_input_768px.jpg"
    marked_preview.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(base_bgr[:, :, ::-1]).save(marked_preview, format="JPEG", quality=85)

    try:
        health = await client.health_check(timeout_s=5.0)
        if not health["ok"]:
            raise RuntimeError(f"VLM health_check failed: {health}")

        # Warmup to populate shared SYSTEM_PROMPT_V3 prefix cache & CUDA kernels
        for w_i in range(args.warmup):
            await _run_one(
                client,
                base_bgr,
                marks,
                scenarios,
                w_i,
                unique_frames=args.unique_frames,
                stream=args.stream,
            )

        levels_report: list[dict[str, Any]] = []
        samples_preview: list[dict[str, Any]] = []
        global_req_id = 0

        for conc in args.concurrencies:
            total_reqs = args.requests_per_level if args.requests_per_level > 0 else max(conc * 2, 8)
            queue: asyncio.Queue[int] = asyncio.Queue()
            for i in range(total_reqs):
                queue.put_nowait(global_req_id + i)
            global_req_id += total_reqs

            outcomes: list[RequestOutcome] = []
            mon = ResourceMonitor(interval_s=0.15)
            mon.start()
            t_start = time.perf_counter()

            async def worker() -> None:
                while True:
                    try:
                        rid = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    out = await _run_one(
                        client,
                        base_bgr,
                        marks,
                        scenarios,
                        rid,
                        unique_frames=args.unique_frames,
                        stream=args.stream,
                    )
                    outcomes.append(out)
                    queue.task_done()

            await asyncio.gather(*(worker() for _ in range(conc)))
            elapsed_s = time.perf_counter() - t_start
            res_stats = mon.stop()

            ok_items = [o for o in outcomes if o.ok]
            latencies = [o.latency_ms for o in ok_items]
            ttfts = [o.ttft_ms for o in ok_items if o.ttft_ms is not None]
            n = len(outcomes)
            n_ok = len(ok_items)

            summary = {
                "concurrency": conc,
                "total_requests": n,
                "succeeded": n_ok,
                "failed": n - n_ok,
                "elapsed_s": round(elapsed_s, 3),
                "aggregate_qps": round(n_ok / max(elapsed_s, 1e-6), 2),
                "ttft_ms": {
                    "p50": _percentile(ttfts, 50),
                    "p95": _percentile(ttfts, 95),
                    "p99": _percentile(ttfts, 99),
                    "avg": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
                },
                "e2e_ms": {
                    "p50": _percentile(latencies, 50),
                    "p95": _percentile(latencies, 95),
                    "p99": _percentile(latencies, 99),
                    "avg": round(sum(latencies) / len(latencies), 2) if latencies else None,
                },
                "quality": {
                    "strict_json_rate": round(sum(o.strict_json for o in ok_items) / max(n, 1), 4),
                    "parsed_json_rate": round(sum(o.parsed_json for o in ok_items) / max(n, 1), 4),
                    "zero_think_rate": round(sum(o.zero_think for o in ok_items) / max(n, 1), 4),
                    "all_4_fields_rate": round(sum(o.all_fields_ok for o in ok_items) / max(n, 1), 4),
                    "emotions_seen": {
                        tag: dict(Counter(o.emotions.get(tag, "") for o in ok_items).most_common())
                        for tag in ("P1", "P2")
                    },
                    "answer_as_expected_rate": round(sum(o.answer_ok for o in ok_items) / max(n, 1), 4),
                    "answer_as_expected": {
                        s.name: f"{sum(o.answer_ok for o in outcomes if o.scenario == s.name)}"
                        f"/{sum(o.scenario == s.name for o in outcomes)}"
                        for s in scenarios
                    },
                    "local_name_bind_rate": round(sum(o.name_bind_ok for o in ok_items) / max(n, 1), 4),
                    "person_emotions_complete_rate": round(
                        sum(o.person_emotions_complete for o in ok_items) / max(n, 1), 4
                    ),
                    "single_line_json_rate": round(
                        sum(("\n" not in o.raw_text.strip()) for o in ok_items) / max(n, 1), 4
                    ),
                    "avg_output_chars": round(sum(len(o.raw_text.strip()) for o in ok_items) / max(n_ok, 1), 1),
                    "avg_summary_chars": round(sum(len(o.bound_summary) for o in ok_items) / max(n_ok, 1), 1),
                },
                "resources": res_stats,
                "errors": [o.error for o in outcomes if o.error][:5],
            }
            levels_report.append(summary)
            if conc == args.concurrencies[0]:
                first_of_each = {o.scenario: o for o in reversed(ok_items)}
                for o in (first_of_each[s.name] for s in scenarios if s.name in first_of_each):
                    samples_preview.append(
                        {
                            "scenario": o.scenario,
                            "ttft_ms": o.ttft_ms,
                            "latency_ms": o.latency_ms,
                            "bound_answer": o.bound_answer,
                            "bound_summary": o.bound_summary,
                            "raw_json": o.raw_text,
                        }
                    )
            print(
                f"[conc={conc:2d}] ok={n_ok}/{n} QPS={summary['aggregate_qps']:5.2f} "
                f"TTFT(p50/p95)={summary['ttft_ms']['p50']}/{summary['ttft_ms']['p95']}ms "
                f"E2E(p50/p95/p99)={summary['e2e_ms']['p50']}/{summary['e2e_ms']['p95']}/{summary['e2e_ms']['p99']}ms "
                f"VRAM_peak={res_stats['vram_peak_mib']}MiB RAM_peak={res_stats['ram_used_peak_gib']}GiB "
                f"JSON={summary['quality']['strict_json_rate']*100:.1f}% "
                f"Bind={summary['quality']['local_name_bind_rate']*100:.1f}% "
                f"PE={summary['quality']['person_emotions_complete_rate']*100:.1f}% "
                f"Answer={summary['quality']['answer_as_expected_rate']*100:.1f}% "
                f"Summary={summary['quality']['avg_summary_chars']:.0f}chars",
                flush=True,
            )
            print(f"          Answer by scenario: {summary['quality']['answer_as_expected']}", flush=True)
            print(f"          Emotions: {summary['quality']['emotions_seen']}", flush=True)

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "base_url": args.base_url,
            "model": args.model,
            "stream": args.stream,
            "unique_frames": args.unique_frames,
            "response_format_json": not args.no_response_format,
            "max_tokens": args.max_tokens,
            "image_path": str(args.image),
            "marked_preview_path": str(marked_preview),
            "health_check": health,
            "levels": levels_report,
            "sample_outputs": samples_preview,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        await client.aclose()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live multi-robot VLM concurrency benchmark for RTX 5090")
    p.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--image", default="benchmarks/assets/desktop_two_people.jpg")
    p.add_argument("--concurrencies", default="1,4,8,16")
    p.add_argument("--requests-per-level", type=int, default=0)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--no-stream", dest="stream", action="store_false", default=True)
    p.add_argument("--same-frame", dest="unique_frames", action="store_false", default=True)
    p.add_argument("--no-response-format", action="store_true", default=False)
    p.add_argument("--output", default="benchmarks/results/bench_qwen4_live.json")
    ns = p.parse_args(argv)
    ns.concurrencies = [int(x.strip()) for x in str(ns.concurrencies).split(",") if x.strip()]
    return ns


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    asyncio.run(run_live_benchmark(args))
    print(f"Saved report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
