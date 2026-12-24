"""Real RGB video backtest & replay engine for Robot Vision V3 (single-stream mono RGB).

Feeds real ``.mp4/.mov/.avi/.mkv`` desktop videos (1280x720 default, adapts cleanly to any
landscape or portrait resolution) through the exact production ``SessionManager`` pipeline
(5-engine TensorRT FP16 fast layer + live Qwen4-35B-A3B slow layer, or offline fake backends
for CI), and outputs:
  1. ``<stem>_report.json``     - Structured performance, tracking, perception, and VLM metrics
  2. ``<stem>_report.md``       - Human-readable Chinese Markdown backtest report + event timeline
  3. ``<stem>_annotated.mp4``   - Visual overlay video (boxes, 133-pt skeleton, mono depth,
                                  attention FSM state, and live Qwen4 semantic/emotion subtitles)

Example (on RTX 5090 with real 5-engine TensorRT + live Qwen4):
    python -m vision_v3 replay \\
        --video data/test_videos/desk_demo.mp4 \\
        --server-config config/server.5090_mono_rgb.json \\
        --register 张三=data/faces/zhangsan.jpg \\
        --sample-fps 12
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision_v3.config import (
    GalleryConfig,
    LiveCalibrationStore,
    load_calibration_config,
    load_robot_registry,
    load_server_config,
)
from vision_v3.contracts.messages import AsrEvent, EmbeddedTelemetry, VisionFeedback
from vision_v3.core.types import StereoFrame, WorldSnapshot
from vision_v3.semantic.service import EMOTION_ZH, emotion_to_zh
from vision_v3.session.manager import SessionManager

_TRIGGER_ZH: dict[str, str] = {
    "scene_change": "场景变化",
    "asr": "语音提问",
    "directive": "大脑指令",
    "heartbeat": "定时巡检",
}

# COCO-17 body skeleton edges for annotated overlay video
_BODY_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
)

_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    # Windows Server / Desktop
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(float(s[idx]), 2)


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _load_cjk_font(size: int) -> Any:
    for path in _CJK_FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover
        return ImageFont.load_default()


def _sample_gpu_optional() -> dict[str, float] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        parts = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        if len(parts) >= 3:
            return {
                "vram_used_mib": round(parts[0], 1),
                "vram_total_mib": round(parts[1], 1),
                "gpu_util_pct": round(parts[2], 1),
            }
    except Exception:
        return None
    return None


class _GpuMonitor:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, float]] = []

    def start(self) -> None:
        if shutil.which("nvidia-smi") is None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = _sample_gpu_optional()
            if s is not None:
                self._samples.append(s)
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._samples:
            return {}
        used = [s["vram_used_mib"] for s in self._samples]
        total = self._samples[0]["vram_total_mib"]
        utils = [s["gpu_util_pct"] for s in self._samples]
        return {
            "vram_total_mib": total,
            "vram_peak_mib": round(max(used), 1),
            "vram_free_min_mib": round(total - max(used), 1),
            "gpu_util_avg_pct": round(sum(utils) / len(utils), 1),
            "samples": len(self._samples),
        }


def _resize_by_max_edge(bgr: np.ndarray, max_edge: int) -> np.ndarray:
    if max_edge <= 0:
        return bgr
    h, w = bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return bgr
    scale = float(max_edge) / float(long_edge)
    nw = max(2, int(round(w * scale)) // 2 * 2)
    nh = max(2, int(round(h * scale)) // 2 * 2)
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _load_asr_script(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    items: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        obj = json.loads(s)
        if isinstance(obj, dict) and "t_s" in obj:
            items.append(
                {
                    "t_s": float(obj["t_s"]),
                    "text": str(obj.get("text", "")),
                    "utterance_id": str(obj.get("utterance_id") or f"script_utt_{idx}"),
                    "speech_s": float(obj["speech_s"]) if obj.get("speech_s") is not None else None,
                    "doa_deg": float(obj["doa_deg"]) if obj.get("doa_deg") is not None else None,
                    "doa_confidence": float(obj.get("doa_confidence", 0.9)),
                    "fired": False,
                }
            )
    items.sort(key=lambda x: x["t_s"])
    return items


def _parse_register_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"Invalid --register spec {raw!r}; expected Name=path/to/face.jpg")
        name, path_str = raw.split("=", 1)
        name = name.strip()
        p = Path(path_str.strip())
        if not name or not p.exists():
            raise FileNotFoundError(f"Registration face image not found for {name!r}: {p}")
        out.append((name, p))
    return out


def _wrap(draw: Any, text: str, font: Any, max_width: int, max_lines: int) -> list[str]:
    """Break text without spaces into lines that fit; whatever is left over ends in an ellipsis."""
    lines: list[str] = []
    while text and len(lines) < max_lines:
        end = len(text)
        while end > 1 and draw.textlength(text[:end], font=font) > max_width:
            end -= 1
        lines.append(text[:end])
        text = text[end:]
    if text:
        lines[-1] = lines[-1][:-1] + "…"
    return lines


def _draw_annotated_frame(
    bgr: np.ndarray,
    snapshot: WorldSnapshot,
    gaze_cmd: Any,
    *,
    t_s: float,
    latest_fb: VisionFeedback | None,
    font_sm: Any,
    font_md: Any,
) -> np.ndarray:
    """Render boxes, 133-pt body skeleton, mono distance, gaze badge, and Chinese VLM subtitle."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    target_id = gaze_cmd.target_person_id

    # 1. Draw object boxes (thin cyan)
    for obj in snapshot.objects:
        b = obj.box.to_int()
        color = (0, 215, 255) if obj.owner_person_id else (180, 180, 80)
        cv2.rectangle(canvas, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, 1)

    # 2. Draw people boxes & COCO-17 body skeleton
    for p in snapshot.people:
        is_target = p.person_id == target_id
        color = (0, 230, 118) if is_target else (255, 160, 40)
        thickness = 3 if is_target else 2
        if p.body_box is not None:
            b = p.body_box.to_int()
            cv2.rectangle(canvas, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, thickness)
        if p.face_box is not None:
            fb = p.face_box.to_int()
            cv2.rectangle(canvas, (fb["x1"], fb["y1"]), (fb["x2"], fb["y2"]), (255, 100, 255), 1)
        if p.keypoints is not None:
            body = p.keypoints.body
            for i, j in _BODY_EDGES:
                if body[i, 2] >= 0.35 and body[j, 2] >= 0.35:
                    p1 = (int(round(body[i, 0])), int(round(body[i, 1])))
                    p2 = (int(round(body[j, 0])), int(round(body[j, 1])))
                    cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)

    # 3. Render Chinese labels + HUD + VLM subtitle bar via Pillow
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img, "RGBA")

    # Top status HUD bar
    hud_h = max(32, int(round(h * 0.055)))
    draw.rectangle([0, 0, w, hud_h], fill=(15, 20, 28, 195))
    target_lbl = gaze_cmd.target_name or gaze_cmd.target_person_id or "-"
    box = gaze_cmd.face_box or gaze_cmd.body_box
    where = f"({(box.x1 + box.x2) // 2},{(box.y1 + box.y2) // 2})" if box is not None else "-"
    hud_text = (
        f"T={_fmt_ts(t_s)}  Frame#{snapshot.frame.frame_id}  "
        f"Mode={gaze_cmd.mode}/{gaze_cmd.state}  Target={target_lbl}  "
        f"At={where}  "
        f"People={len(snapshot.people)}"
    )
    draw.text((10, max(4, (hud_h - 18) // 2)), hud_text, fill=(240, 248, 255, 255), font=font_sm)

    # Per-person rich tag
    for p in snapshot.people:
        if p.body_box is None:
            continue
        b = p.body_box.to_int()
        who = p.name if (p.name and p.identity_state == "identified") else p.person_id
        dist_s = f" ~{p.distance_m:.2f}m" if p.distance_m is not None else ""
        flags: list[str] = []
        if p.facing_robot:
            flags.append("看机")
        if p.lip_speaking:
            flags.append("说话")
        if p.is_waving:
            flags.append("挥手")
        if p.motion_state == "moving_left":
            flags.append("左移")
        elif p.motion_state == "moving_right":
            flags.append("右移")
        if p.held_objects:
            flags.append("持:" + ",".join(p.held_objects[:2]))
        if latest_fb is not None and p.person_id in latest_fb.person_emotions:
            flags.append(emotion_to_zh(latest_fb.person_emotions[p.person_id]))
        tag = f"{who}{dist_s}" + (f" [{' '.join(flags)}]" if flags else "")
        bbox = draw.textbbox((0, 0), tag, font=font_sm)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ty = max(hud_h + 2, b["y1"] - th - 8)
        bg_col = (0, 150, 75, 210) if p.person_id == target_id else (35, 95, 180, 200)
        draw.rectangle([b["x1"], ty, min(w - 1, b["x1"] + tw + 10), ty + th + 6], fill=bg_col)
        draw.text((b["x1"] + 5, ty + 2 - bbox[1]), tag, fill=(255, 255, 255, 255), font=font_sm)

    # Bottom Qwen4 semantic subtitle bar (Chinese emotion & trigger labels)
    if latest_fb is not None and (latest_fb.semantic_answer or latest_fb.scene_summary):
        emo_zh = emotion_to_zh(latest_fb.emotion, latest_fb.emotion_intensity)
        trig_zh = _TRIGGER_ZH.get(latest_fb.trigger, latest_fb.trigger)
        ans = f"看图失败：{latest_fb.error}" if latest_fb.error else latest_fb.semantic_answer
        rows = [
            (line, font_md, (255, 240, 160, 255))
            for line in _wrap(draw, f"[Qwen4/{trig_zh} | 情绪:{emo_zh}] {ans}", font_md, w - 24, 1)
        ]
        if latest_fb.scene_summary:
            rows += [
                (line, font_sm, (205, 225, 245, 255))
                for line in _wrap(draw, f"场景摘要: {latest_fb.scene_summary}", font_sm, w - 24, 2)
            ]
        heights = [draw.textbbox((0, 0), "国", font=font)[3] + 6 for _line, font, _fill in rows]
        y = h - sum(heights) - 8
        draw.rectangle([0, y - 4, w, h], fill=(12, 16, 24, 210))
        for (line, font, fill), height in zip(rows, heights):
            draw.text((12, y), line, fill=fill, font=font)
            y += height

    return cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def _render_markdown_report(report: dict[str, Any]) -> str:
    vid = report["video"]
    perf = report["performance"]
    perc = report["perception_summary"]
    vlm = report["vlm_summary"]
    res = perf.get("resources") or {}

    lines = [
        f"# Robot Vision V3 单目 RGB 真实视频回测报告 — `{Path(vid['path']).name}`",
        "",
        f"> 回测时间：{report['timestamp']} | 配置：`{report['server_config']}` | 机器人：`{report['robot_id']}`",
        "",
        "## 1. 视频与性能指标",
        "",
        "| 指标 | 实测结果 |",
        "| :--- | :--- |",
        f"| 视频分辨率（原 / 处理） | `{vid['native_width']}x{vid['native_height']}` → `{vid['processed_width']}x{vid['processed_height']}` |",
        f"| 视频帧率 / 采样帧率 / 时长 | `{vid['native_fps']} FPS` / `{vid['sample_fps']} FPS` / `{vid['duration_s']} s`（共处理 `{vid['frames_processed']}` 帧） |",
        f"| 端到端回测吞吐 | **`{perf['effective_fps']} FPS`**（总耗时 `{perf['wall_s']} s`） |",
        f"| 快层 GPU 推理 P50 / P95 / P99 | `{perf['fast_infer_ms']['p50']} / {perf['fast_infer_ms']['p95']} / {perf['fast_infer_ms']['p99']} ms` |",
        f"| 单帧端到端 P50 / P95 / P99 | `{perf['frame_e2e_ms']['p50']} / {perf['frame_e2e_ms']['p95']} / {perf['frame_e2e_ms']['p99']} ms` |",
        f"| FaceReID 执行 / 跳帧率 | `{perf['face_reid_runs']}` 次 / **`{perf['face_reid_skip_rate']*100:.1f}%`** |",
        f"| Stereo 深度分支状态 | `{perf['stereo_backend']}` |",
    ]
    if res:
        lines.append(
            f"| GPU 显存峰值 / 最小余量 / 利用率均值 | `{res['vram_peak_mib']} MiB` / **`{res['vram_free_min_mib']} MiB`** / `{res['gpu_util_avg_pct']}%` |"
        )

    emo_dist_zh = {f"{emotion_to_zh(k)}({k})": v for k, v in (vlm.get("emotion_counts") or {}).items()}
    lines.extend(
        [
            "",
            "## 2. 单目感知、跟踪与注意力质量",
            "",
            "| 维度 | 实测统计 |",
            "| :--- | :--- |",
            f"| 帧均 / 峰值检出人数 | `{perc['avg_people_per_frame']}` / `{perc['max_people_in_frame']}` |",
            f"| 独立 Track ID 数 / 估计切 ID 次数 | `{perc['unique_track_ids']}` / `{perc['track_id_switches']}` |",
            f"| 已注册姓名命中帧数 / 分布 | `{perc['identified_frames']}` 帧 / `{perc['identified_names_counts']}` |",
            f"| 单目先验测距（min / median / max） | `{perc['mono_distance_m']}`（来源分布：`{perc['depth_source_counts']}`） |",
            f"| 正看机器人占比 / 唇动 / 挥手 / 表情微变化帧数 | `{perc['facing_robot_ratio']*100:.1f}%` / `{perc['lip_speaking_frames']}` / `{perc['waving_frames']}` / `{perc['expression_changed_frames']}` |",
            f"| 检出物体分布 | `{perc['detected_objects_counts']}` |",
            f"| 单目手持物关联分布 | `{perc['held_object_counts']}` |",
            f"| 注意力状态机分布 | `{perc['attention_mode_counts']}` |",
            "",
            "## 3. 慢层 VLM 语义与表情质量",
            "",
            "| 指标 | 实测结果 |",
            "| :--- | :--- |",
            f"| VLM 触发次数 / 成功次数 | `{vlm['calls']}` / `{vlm['succeeded']}` |",
            f"| VLM 耗时 P50 / P95 / Max | `{vlm['vlm_ms']['p50']} / {vlm['vlm_ms']['p95']} / {vlm['vlm_ms']['max']} ms` |",
            f"| 挥手、快速走过：检测到 / 有描述 / 漏掉 | `{vlm['urgent']['raised']}` / `{vlm['urgent']['described']}` / `{vlm['urgent']['missed']}` |",
            f"| 从画面出现到给出描述 P50 / 最慢 | `{vlm['urgent']['wait_ms']['p50']} / {vlm['urgent']['wait_ms']['max']} ms` |",
            f"| 本地姓名绑定命中次数 | `{vlm['name_bind_hits']}` |",
            f"| 情绪输出分布（{len(EMOTION_ZH)}类） | `{emo_dist_zh}` |",
            "",
            "## 4. 关键事件与 Qwen4 语义回测时间轴",
            "",
            "| 视频时间 | 帧号 | 触发源 | 注意力状态 / 目标 | 距离 | 事件 | Qwen4 语义回答 / 场景摘要 | 情绪 / 人物表情 | VLM耗时 |",
            "| :---: | :---: | :---: | :--- | :---: | :--- | :--- | :--- | :---: |",
        ]
    )
    all_tl = report["timeline"]
    max_rows = 120
    if len(all_tl) <= max_rows:
        display_tl = all_tl
    else:
        # Always preserve ALL VLM semantic rows first, then evenly sample remaining key events
        vlm_indices = [
            i
            for i, it in enumerate(all_tl)
            if (it.get("vlm_ms") or 0) > 0 or it.get("trigger") in {"asr", "scene_change", "directive", "heartbeat"}
        ]
        selected_idx: set[int] = set(vlm_indices)
        rem_budget = max(0, max_rows - len(selected_idx))
        other_indices = [i for i in range(len(all_tl)) if i not in selected_idx]
        if rem_budget > 0 and other_indices:
            if len(other_indices) <= rem_budget:
                selected_idx.update(other_indices)
            else:
                step = len(other_indices) / float(rem_budget)
                for k in range(rem_budget):
                    selected_idx.add(other_indices[min(len(other_indices) - 1, int(k * step))])
        display_tl = [all_tl[i] for i in sorted(selected_idx)]

    for item in display_tl:
        ev_str = ", ".join(item.get("events") or [])[:48] or "-"
        answer = f"看图失败：{item['error']}" if item.get("error") else item.get("semantic_answer")
        ans = "<br>".join(part for part in (answer, item.get("scene_summary")) if part).replace("|", "｜") or "-"
        emo = emotion_to_zh(item.get("emotion"), item.get("emotion_intensity"))
        pe_raw = item.get("person_emotions") or {}
        pe_zh = {k: emotion_to_zh(v) for k, v in pe_raw.items()}
        emo_cell = f"{emo}" + (f" / `{pe_zh}`" if pe_zh else "")
        dist_s = f"{item['distance_m']:.2f}m" if item.get("distance_m") is not None else "-"
        vlm_s = f"{item['vlm_ms']:.0f}ms" if item.get("vlm_ms") else "-"
        lines.append(
            f"| `{item['t_str']}` | {item['frame_id']} | `{item['trigger']}` | `{item['gaze_mode']}` → `{item['gaze_target'] or '-'}` | {dist_s} | {ev_str} | {ans} | {emo_cell} | {vlm_s} |"
        )
    if len(display_tl) < len(all_tl):
        lines.append(f"\n> 注：时间轴共记录 `{len(all_tl)}` 条事件，上表已完整保留全部 VLM 语义行并均匀抽样其余关键事件。")
    if not all_tl:
        lines.append("| - | - | - | - | - | 无事件触发 | - | - | - |")

    if report.get("annotated_video"):
        lines.extend(["", f"可视化标注回放视频：`{report['annotated_video']}`"])
    return "\n".join(lines) + "\n"


async def run_video_replay(
    video_path: Path,
    *,
    server_config_path: Path,
    calibration_path: Path,
    robots_path: Path,
    robot_id: str = "robot_a",
    sample_fps: float = 15.0,
    max_frames: int = 0,
    resize_max_edge: int = 0,
    register_specs: list[str] | None = None,
    asr_script_path: Path | None = None,
    output_dir: Path | None = None,
    annotate: bool = True,
    sync_semantic: bool = True,
    realtime_pacing: bool = False,
) -> dict[str, Any]:
    """Replay a real RGB video through Robot Vision V3 and emit JSON + Markdown + annotated MP4."""
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(native_fps) or native_fps <= 0.1:
        native_fps = 30.0
    eff_sample_fps = native_fps if sample_fps <= 0 else min(native_fps, float(sample_fps))
    sample_dt_s = 1.0 / max(eff_sample_fps, 0.5)
    actual_out_fps = eff_sample_fps

    out_dir = output_dir or (Path("benchmarks/results") / f"replay_{video_path.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_pairs = _parse_register_specs(register_specs or [])
    asr_events = _load_asr_script(asr_script_path)

    with tempfile.TemporaryDirectory() as tmp:
        srv = load_server_config(server_config_path)
        srv = srv.model_copy(
            update={
                "service": srv.service.model_copy(update={"clock_log_path": None}),
                "gallery": GalleryConfig(root=str(Path(tmp) / "gal"), state_root=str(Path(tmp) / "state")),
                "semantic_vlm": srv.semantic_vlm.model_copy(
                    update={"async_frame_semantic": False if sync_semantic else srv.semantic_vlm.async_frame_semantic}
                ),
            }
        )
        cal = LiveCalibrationStore(load_calibration_config(calibration_path))
        reg = load_robot_registry(robots_path)
        mgr = SessionManager(srv, calibration_store=cal, robot_registry=reg)

        writer: cv2.VideoWriter | None = None
        annotated_path: Path | None = None
        gpu_mon = _GpuMonitor(interval_s=0.25)

        try:
            await asyncio.to_thread(mgr.gpu_pool.warmup)

            registered_info: list[dict[str, Any]] = []
            for idx, (name, face_path) in enumerate(reg_pairs, start=1):
                face_bgr = cv2.imread(str(face_path))
                if face_bgr is None:
                    raise RuntimeError(f"Could not read registration image: {face_path}")
                res = mgr.gallery_manager.register(
                    tenant_id=reg.profile_for(robot_id).tenant_id,
                    face_id=f"replay_u{idx:02d}",
                    name=name,
                    crops_bgr=[face_bgr],
                )
                registered_info.append(res)

            sess = mgr.get_or_create(robot_id)
            gpu_mon.start()
            t_wall0 = time.perf_counter()

            fast_infer_ms: list[float] = []
            frame_e2e_ms: list[float] = []
            vlm_ms_samples: list[float] = []
            vlm_calls = 0
            vlm_succeeded = 0
            vlm_name_bind_hits = 0
            emotion_counts: Counter[str] = Counter()
            person_emotions_hits = 0
            questions: dict[asyncio.Task[VisionFeedback | None], str] = {}

            # Waving and hurrying past have to be described promptly, so the report says how promptly
            urgent_total = 0
            urgent_open: dict[str, float] = {}  # not described yet -> when the first frame showing it came in
            urgent_seen_s: dict[str, float] = {}  # last video time at which it was visible
            urgent_waits_ms: list[float] = []
            rearm_s = sess.calibration_store.current.semantic_trigger.event_rearm_ms / 1000.0

            people_per_frame: list[int] = []
            unique_tracks: set[str] = set()
            prev_track_set: set[str] = set()
            track_switches = 0
            identified_frames = 0
            identified_names: Counter[str] = Counter()
            mono_distances: list[float] = []
            depth_sources: Counter[str] = Counter()
            facing_obs = 0
            total_person_obs = 0
            lip_speaking_frames = 0
            waving_frames = 0
            expr_changed_frames = 0
            detected_objects: Counter[str] = Counter()
            held_objects: Counter[str] = Counter()
            attention_modes: Counter[str] = Counter()
            timeline: list[dict[str, Any]] = []

            registered_names = {name for name, _ in reg_pairs}
            prev_gaze_key: tuple[Any, ...] | None = None
            latest_fb: VisionFeedback | None = None
            processed_w, processed_h = native_w, native_h
            raw_idx = 0
            proc_idx = 0
            next_sample_t_s = 0.0
            base_device_ts_ms = 2000
            device_ts_ms = base_device_ts_ms
            sess.clock_ms = lambda: device_ts_ms  # frames and speech share the video's time, not the wall clock
            font_sm: Any = None
            font_md: Any = None

            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                cur_raw = raw_idx
                raw_idx += 1
                t_video_s = cur_raw / native_fps
                if eff_sample_fps < native_fps - 1e-6:
                    if t_video_s + 1e-6 < next_sample_t_s:
                        continue
                    while next_sample_t_s <= t_video_s + 1e-6:
                        next_sample_t_s += sample_dt_s
                if max_frames > 0 and proc_idx >= max_frames:
                    break

                frame_bgr = _resize_by_max_edge(frame_bgr, resize_max_edge)
                processed_h, processed_w = frame_bgr.shape[:2]
                if annotate and writer is None:
                    annotated_path = out_dir / f"{video_path.stem}_annotated.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    candidate = cv2.VideoWriter(str(annotated_path), fourcc, actual_out_fps, (processed_w, processed_h))
                    if candidate.isOpened():
                        writer = candidate
                        font_sm = _load_cjk_font(max(14, round(processed_h / 44)))
                        font_md = _load_cjk_font(max(16, round(processed_h / 36)))
                    else:
                        candidate.release()
                        annotated_path = None

                proc_idx += 1
                device_ts_ms = base_device_ts_ms + int(round(t_video_s * 1000.0))

                # Inject scripted DOA telemetry if scheduled near current video time
                for ev in asr_events:
                    if not ev["fired"] and ev["doa_deg"] is not None and abs(ev["t_s"] - t_video_s) <= 0.6:
                        sess.update_telemetry(
                            EmbeddedTelemetry(
                                robot_id=robot_id,
                                device_ts_ms=device_ts_ms,
                                doa_deg=ev["doa_deg"],
                                doa_confidence=ev["doa_confidence"],
                                vad_active=True,
                            )
                        )

                tf0 = time.perf_counter()
                sframe = StereoFrame(
                    robot_id=robot_id,
                    frame_id=proc_idx,
                    device_ts_ms=device_ts_ms,
                    received_ts_ms=device_ts_ms + 5,
                    left_bgr=frame_bgr,
                    right_bgr=None,  # single-stream monocular RGB
                )
                step = await sess.process_frame(sframe)
                dt_ms = (time.perf_counter() - tf0) * 1000.0
                frame_e2e_ms.append(round(dt_ms, 2))
                fast_infer_ms.append(float(step.snapshot.timings_ms.get("fast_infer_ms", 0.0)))

                snap = step.snapshot
                people_per_frame.append(len(snap.people))
                cur_tracks = {p.person_id for p in snap.people}
                if prev_track_set and len(cur_tracks) == len(prev_track_set) and cur_tracks != prev_track_set:
                    track_switches += len(cur_tracks - prev_track_set)
                unique_tracks.update(cur_tracks)
                prev_track_set = cur_tracks

                has_id = False
                has_lip = False
                has_wave = False
                has_expr = False
                for p in snap.people:
                    total_person_obs += 1
                    depth_sources[p.depth_source] += 1
                    if p.distance_m is not None:
                        mono_distances.append(float(p.distance_m))
                    if p.facing_robot:
                        facing_obs += 1
                    if p.lip_speaking:
                        has_lip = True
                    if p.is_waving:
                        has_wave = True
                    if p.expression_changed:
                        has_expr = True
                    if p.identity_state == "identified" and p.name:
                        has_id = True
                        identified_names[p.name] += 1
                    for obj_lbl in p.held_objects:
                        held_objects[obj_lbl] += 1
                if has_id:
                    identified_frames += 1
                if has_lip:
                    lip_speaking_frames += 1
                if has_wave:
                    waving_frames += 1
                if has_expr:
                    expr_changed_frames += 1
                for obj in snap.objects:
                    detected_objects[obj.label] += 1

                cmd = step.gaze_command
                attention_modes[cmd.mode] += 1

                def _record_vlm(fb: VisionFeedback, ev_list: list[str]) -> None:
                    nonlocal vlm_calls, vlm_succeeded, vlm_name_bind_hits, person_emotions_hits, latest_fb
                    latest_fb = fb
                    vlm_calls += 1
                    vms = float(fb.timings_ms.get("vlm_ms", 0.0))
                    if fb.status == "ok":
                        for event in urgent_open.keys() & set(fb.events):
                            urgent_waits_ms.append(round((time.perf_counter() - urgent_open.pop(event)) * 1000, 1))
                        vlm_succeeded += 1
                        vlm_ms_samples.append(round(vms, 2))
                    if fb.emotion:
                        emotion_counts[fb.emotion] += 1
                    if fb.person_emotions:
                        person_emotions_hits += 1
                    if any(
                        f"（{n}）" in fb.semantic_answer or f"（{n}）" in fb.scene_summary
                        for n in registered_names
                    ):
                        vlm_name_bind_hits += 1
                    timeline.append(
                        {
                            "t_s": round(t_video_s, 2),
                            "t_str": _fmt_ts(t_video_s),
                            "frame_id": fb.frame_id,
                            "trigger": fb.trigger,
                            "events": list(ev_list),
                            "gaze_mode": cmd.mode,
                            "gaze_target": cmd.target_name or cmd.target_person_id,
                            "distance_m": cmd.distance_m,
                            "error": fb.error,
                            "semantic_answer": fb.semantic_answer,
                            "scene_summary": fb.scene_summary,
                            "emotion": fb.emotion,
                            "emotion_intensity": fb.emotion_intensity,
                            "person_emotions": dict(fb.person_emotions),
                            "vlm_ms": round(vms, 2),
                        }
                    )

                for event in step.attention.events:
                    if event.startswith(("person_waving:", "person_passing:")):
                        if t_video_s - urgent_seen_s.get(event, float("-inf")) > rearm_s:
                            urgent_open[event] = tf0
                            urgent_total += 1
                        urgent_seen_s[event] = t_video_s

                for question in [q for q in questions if q.done()]:
                    label, answer = questions.pop(question), question.result()
                    if answer is not None:
                        _record_vlm(answer, [label])

                if step.feedback is not None:
                    _record_vlm(step.feedback, step.feedback.events)
                else:
                    gaze_key = (cmd.mode, cmd.target_person_id, cmd.target_name)
                    if gaze_key != prev_gaze_key or step.attention.events:
                        timeline.append(
                            {
                                "t_s": round(t_video_s, 2),
                                "t_str": _fmt_ts(t_video_s),
                                "frame_id": proc_idx,
                                "trigger": "event" if step.attention.events else "gaze_change",
                                "events": list(step.attention.events),
                                "gaze_mode": cmd.mode,
                                "gaze_target": cmd.target_name or cmd.target_person_id,
                                "distance_m": cmd.distance_m,
                                "semantic_answer": "",
                                "scene_summary": "",
                                "emotion": None,
                                "person_emotions": {},
                                "vlm_ms": 0.0,
                            }
                        )
                prev_gaze_key = (cmd.mode, cmd.target_person_id, cmd.target_name)

                # Trigger scripted ASR events scheduled at or before current video timestamp
                for ev in asr_events:
                    if not ev["fired"] and t_video_s >= ev["t_s"]:
                        ev["fired"] = True
                        label = f"asr:{ev['text'][:20]}"
                        question = asyncio.create_task(
                            sess.handle_asr(
                                AsrEvent(
                                    robot_id=robot_id,
                                    utterance_id=ev["utterance_id"],
                                    text=ev["text"],
                                    is_final=True,
                                    speech_started_ago_ms=None if ev["speech_s"] is None else round(ev["speech_s"] * 1000),
                                    speech_ended_ago_ms=None if ev["speech_s"] is None else 0,
                                )
                            )
                        )
                        if not sync_semantic:
                            questions[question] = label  # the video goes on while the model answers
                        elif (asr_fb := await question) is not None:
                            _record_vlm(asr_fb, [label])

                if writer is not None:
                    ann = _draw_annotated_frame(
                        frame_bgr,
                        snap,
                        cmd,
                        t_s=t_video_s,
                        latest_fb=latest_fb,
                        font_sm=font_sm,
                        font_md=font_md,
                    )
                    writer.write(ann)

                if realtime_pacing and actual_out_fps > 0:
                    rem = (1.0 / actual_out_fps) - (time.perf_counter() - tf0)
                    if rem > 0:
                        await asyncio.sleep(rem)

            for question, label in questions.items():
                if (answer := await question) is not None:
                    _record_vlm(answer, [label])
            # Flush any trailing async semantic task when running with --async-semantic
            if sess._semantic_inflight is not None and not sess._semantic_inflight.done():
                try:
                    await sess._semantic_inflight
                except Exception:
                    pass
            if sess._pending_async_feedback is not None:
                pending_item = sess._pending_async_feedback
                sess._pending_async_feedback = None
                trailing_fb = pending_item[1] if isinstance(pending_item, tuple) else pending_item
                _record_vlm(trailing_fb, ["async_flush"])

            wall_s = time.perf_counter() - t_wall0
            gpu_res = gpu_mon.stop()
            st_snap = sess.state_snapshot()
            fr_runs = int(st_snap.get("face_reid_runs", 0))
            fr_skips = int(st_snap.get("face_reid_skips", 0))

            report: dict[str, Any] = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "server_config": str(server_config_path),
                "robot_id": robot_id,
                "registered_gallery": registered_info,
                "video": {
                    "path": str(video_path),
                    "native_width": native_w,
                    "native_height": native_h,
                    "processed_width": processed_w,
                    "processed_height": processed_h,
                    "native_fps": round(native_fps, 2),
                    "sample_fps": round(actual_out_fps, 2),
                    "duration_s": round(raw_idx / native_fps, 2),
                    "frames_processed": proc_idx,
                },
                "performance": {
                    "wall_s": round(wall_s, 3),
                    "effective_fps": round(proc_idx / max(wall_s, 1e-6), 2),
                    "fast_infer_ms": {
                        "p50": _percentile(fast_infer_ms, 50),
                        "p95": _percentile(fast_infer_ms, 95),
                        "p99": _percentile(fast_infer_ms, 99),
                        "max": round(max(fast_infer_ms), 2) if fast_infer_ms else None,
                    },
                    "frame_e2e_ms": {
                        "p50": _percentile(frame_e2e_ms, 50),
                        "p95": _percentile(frame_e2e_ms, 95),
                        "p99": _percentile(frame_e2e_ms, 99),
                        "max": round(max(frame_e2e_ms), 2) if frame_e2e_ms else None,
                    },
                    "face_reid_runs": fr_runs,
                    "face_reid_skips": fr_skips,
                    "face_reid_skip_rate": round(fr_skips / max(fr_runs + fr_skips, 1), 4),
                    "stereo_backend": srv.gpu_pool.stereo_depth.backend,
                    "gpu_pool": mgr.gpu_pool.stats(),
                    "resources": gpu_res,
                },
                "perception_summary": {
                    "avg_people_per_frame": round(sum(people_per_frame) / max(len(people_per_frame), 1), 2),
                    "max_people_in_frame": max(people_per_frame) if people_per_frame else 0,
                    "unique_track_ids": len(unique_tracks),
                    "track_id_switches": track_switches,
                    "identified_frames": identified_frames,
                    "identified_names_counts": dict(identified_names),
                    "mono_distance_m": (
                        {
                            "min": round(min(mono_distances), 3),
                            "median": round(float(np.median(mono_distances)), 3),
                            "max": round(max(mono_distances), 3),
                        }
                        if mono_distances
                        else None
                    ),
                    "depth_source_counts": dict(depth_sources),
                    "facing_robot_ratio": round(facing_obs / max(total_person_obs, 1), 4),
                    "lip_speaking_frames": lip_speaking_frames,
                    "waving_frames": waving_frames,
                    "expression_changed_frames": expr_changed_frames,
                    "detected_objects_counts": dict(detected_objects),
                    "held_object_counts": dict(held_objects),
                    "attention_mode_counts": dict(attention_modes),
                },
                "vlm_summary": {
                    "calls": vlm_calls,
                    "succeeded": vlm_succeeded,
                    "vlm_ms": {
                        "p50": _percentile(vlm_ms_samples, 50),
                        "p95": _percentile(vlm_ms_samples, 95),
                        "max": round(max(vlm_ms_samples), 2) if vlm_ms_samples else None,
                    },
                    "name_bind_hits": vlm_name_bind_hits,
                    "emotion_counts": dict(emotion_counts),
                    "person_emotions_hits": person_emotions_hits,
                    "urgent": {
                        "raised": urgent_total,
                        "described": len(urgent_waits_ms),
                        "missed": sorted(urgent_open),
                        "wait_ms": {
                            "p50": _percentile(urgent_waits_ms, 50),
                            "max": max(urgent_waits_ms, default=None),
                        },
                    },
                },
                "timeline": timeline,
                "annotated_video": str(annotated_path) if annotated_path is not None else None,
            }

            json_path = out_dir / f"{video_path.stem}_report.json"
            md_path = out_dir / f"{video_path.stem}_report.md"
            json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            md_path.write_text(_render_markdown_report(report), encoding="utf-8")
            report["report_json"] = str(json_path)
            report["report_md"] = str(md_path)
            return report
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            await mgr.aclose()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Robot Vision V3 Real RGB Video Replay & Backtest Tool")
    p.add_argument("--video", type=Path, required=True, help="Input RGB video file (.mp4/.mov/.avi/.mkv)")
    p.add_argument("--server-config", type=Path, default=Path("config/server.5090_mono_rgb.json"))
    p.add_argument("--calibration", type=Path, default=Path("config/calibration.json"))
    p.add_argument("--robots", type=Path, default=Path("config/robots.example.json"))
    p.add_argument("--robot-id", default="robot_a")
    p.add_argument("--sample-fps", type=float, default=15.0, help="Target replay sample FPS (0 = native FPS)")
    p.add_argument("--max-frames", type=int, default=0, help="Cap total replayed frames (0 = entire video)")
    p.add_argument("--resize-max-edge", type=int, default=0, help="Optional max-edge cap (0 = keep native resolution)")
    p.add_argument("--register", action="append", default=[], help="Register face into gallery: Name=path/to/face.jpg")
    p.add_argument("--asr-script", type=Path, default=None, help="Optional JSONL of finished sentences: t_s, text, optional speech_s (seconds of talking up to t_s), doa_deg")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--no-annotate", action="store_true", help="Skip generating annotated overlay MP4")
    p.add_argument("--async-semantic", action="store_true", help="Keep server async_frame_semantic instead of forcing sync capture")
    p.add_argument("--realtime-pacing", action="store_true", help="Pace replay to wall-clock sample FPS")
    args = p.parse_args(argv)

    rep = asyncio.run(
        run_video_replay(
            args.video,
            server_config_path=args.server_config,
            calibration_path=args.calibration,
            robots_path=args.robots,
            robot_id=args.robot_id,
            sample_fps=args.sample_fps,
            max_frames=args.max_frames,
            resize_max_edge=args.resize_max_edge,
            register_specs=args.register,
            asr_script_path=args.asr_script,
            output_dir=args.output_dir,
            annotate=not args.no_annotate,
            sync_semantic=not args.async_semantic,
            realtime_pacing=args.realtime_pacing,
        )
    )
    print(f"Replay complete -> MD: {rep['report_md']} | JSON: {rep['report_json']}", flush=True)
    if rep.get("annotated_video"):
        print(f"Annotated video  -> {rep['annotated_video']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
