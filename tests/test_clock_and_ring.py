"""Tests for 6-stage PipelineClock and source-clock-aligned FrameRing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from vision_v3.core.clock import ClockRecorder, PipelineSpan
from vision_v3.core.frame_ring import FrameRing
from vision_v3.core.types import StereoFrame, WorldSnapshot


def _make_snapshot(frame_id: int, device_ts_ms: int, *, head_moving: bool = False) -> WorldSnapshot:
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    frame = StereoFrame(
        robot_id="robot_a",
        frame_id=frame_id,
        device_ts_ms=device_ts_ms,
        received_ts_ms=device_ts_ms + 10,
        left_bgr=img,
        head_moving=head_moving,
    )
    return WorldSnapshot(robot_id="robot_a", frame=frame)


def test_clock_recorder_persists_jsonl_and_percentiles(tmp_path: Path) -> None:
    log_file = tmp_path / "clock.jsonl"
    recorder = ClockRecorder(log_file, window=64)
    for i in range(10):
        span = PipelineSpan("robot_a", frame_id=i + 1)
        span.record("capture_age_ms", 10.0 + i)
        span.record("batch_queue_ms", 2.0)
        span.record("fast_infer_ms", 8.0 + i * 0.5)
        span.record("fusion_attn_ms", 1.5)
        span.record("semantic_ms", 0.0)
        span.record("dispatch_ms", 0.4)
        recorder.commit(span)

    summary = recorder.summary()
    assert summary["capture_age_ms"]["count"] == 10
    assert summary["capture_age_ms"]["p50_ms"] >= 14.0
    assert summary["capture_age_ms"]["max_ms"] == 19.0
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10
    assert json.loads(lines[-1])["frame_id"] == 10


def test_frame_ring_shows_after_and_async_wait_after_head_settle() -> None:
    async def scenario() -> None:
        ring: FrameRing[WorldSnapshot] = FrameRing(maxlen=8)
        ring.push(_make_snapshot(1, 1000, head_moving=False))
        ring.push(_make_snapshot(2, 1100, head_moving=True))

        # Stale frame before 1150 is rejected; moving frame at 1100 is rejected when require_head_still=True
        assert ring.shows_after(1150) is None
        assert ring.shows_after(1050, require_head_still=True) is None

        async def producer() -> None:
            await asyncio.sleep(0.02)
            ring.push(_make_snapshot(3, 1200, head_moving=True))  # still turning
            await asyncio.sleep(0.02)
            ring.push(_make_snapshot(4, 1260, head_moving=False))  # settled!

        task = asyncio.create_task(producer())
        snap = await ring.wait_after(1150, require_head_still=True, timeout_s=0.5)
        await task
        assert snap is not None
        assert snap.frame.frame_id == 4
        assert snap.frame.head_moving is False

    asyncio.run(scenario())
