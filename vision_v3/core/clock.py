"""Six-stage monotonic latency observability (inspired by Freefall's SessionClock).

Records exact per-stage monotonic durations across concurrent robots:
  1. capture_age_ms   : device capture -> cloud ingest arrival
  2. batch_queue_ms   : waiting inside DynamicMicroBatcher
  3. fast_infer_ms    : GPU fast pool (DetPose + Stereo + FaceReID)
  4. fusion_attn_ms   : 3D stereo fusion + tracking + DOA/ASR attention
  5. semantic_ms      : slow unified VLM / bounded Decider (0 when skipped)
  6. dispatch_ms      : output serialization & emission
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

STAGES = (
    "capture_age_ms",
    "batch_queue_ms",
    "fast_infer_ms",
    "fusion_attn_ms",
    "semantic_ms",
    "dispatch_ms",
)


@dataclass(slots=True)
class PipelineSpan:
    robot_id: str
    frame_id: int
    trigger: str = "frame"
    started_mono: float = field(default_factory=time.perf_counter)
    stages: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def record(self, stage: str, ms: float) -> None:
        if math.isfinite(ms) and ms >= 0.0:
            self.stages[stage] = round(float(ms), 3)

    def measure(self, stage: str):
        return _StageTimer(self, stage)

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self.started_mono) * 1000.0, 3)

    def to_record(self) -> dict[str, Any]:
        return {
            "ts_ms": int(time.time() * 1000),
            "robot_id": self.robot_id,
            "frame_id": self.frame_id,
            "trigger": self.trigger,
            "total_ms": self.total_ms,
            "stages": dict(self.stages),
            "meta": dict(self.metadata),
        }


class _StageTimer:
    __slots__ = ("_span", "_stage", "_t0")

    def __init__(self, span: PipelineSpan, stage: str) -> None:
        self._span = span
        self._stage = stage
        self._t0 = 0.0

    def __enter__(self) -> "_StageTimer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed = (time.perf_counter() - self._t0) * 1000.0
        self._span.record(self._stage, self._span.stages.get(self._stage, 0.0) + elapsed)


@dataclass(frozen=True, slots=True)
class StageStats:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
        }


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(math.ceil(q * len(sorted_values))) - 1))
    return round(sorted_values[idx], 3)


class ClockRecorder:
    """Thread-safe ring + optional JSONL sink for multi-robot latency observability."""

    def __init__(
        self, log_path: str | Path | None = None, *, window: int = 512, max_log_mb: float = 500.0
    ) -> None:
        self._lock = threading.Lock()
        self._window = max(16, int(window))
        self._samples: dict[str, deque[float]] = {
            stage: deque(maxlen=self._window) for stage in (*STAGES, "total_ms")
        }
        self._recent_records: deque[dict[str, Any]] = deque(maxlen=64)
        self._log_path = Path(log_path) if log_path else None
        self._max_log_bytes = max_log_mb * 1_000_000
        self._log_failing = False
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def commit(self, span: PipelineSpan) -> dict[str, Any]:
        record = span.to_record()
        with self._lock:
            self._samples["total_ms"].append(float(record["total_ms"]))
            for stage, value in record["stages"].items():
                if stage not in self._samples:
                    self._samples[stage] = deque(maxlen=self._window)
                self._samples[stage].append(float(value))
            self._recent_records.append(record)
            if self._log_path is not None:
                self._write(self._log_path, record)
        return record

    def _write(self, path: Path, record: dict[str, Any]) -> None:
        """Append to the log, which together with one older file stays below the limit.

        Failing, e.g. because the disk is full, only costs measurements and must not stop the frame.
        """
        try:
            with path.open("ab") as fh:
                fh.write(json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n")
                full = fh.tell() >= self._max_log_bytes / 2
            if full:  # Windows refuses while somebody reads the file; the next frame tries again
                path.replace(path.with_name(f"{path.name}.1"))
        except OSError as exc:
            if not self._log_failing:
                logger.warning("cannot write %s: %s", path, exc)
            self._log_failing = True
        else:
            self._log_failing = False

    def summary(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            out: dict[str, dict[str, float | int]] = {}
            for stage, values in self._samples.items():
                if not values:
                    continue
                ordered = sorted(values)
                out[stage] = StageStats(
                    count=len(ordered),
                    p50_ms=_percentile(ordered, 0.50),
                    p95_ms=_percentile(ordered, 0.95),
                    p99_ms=_percentile(ordered, 0.99),
                    max_ms=round(ordered[-1], 3),
                ).to_dict()
            return out

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent_records)[-max(1, limit) :]
