"""Tests for 6-stage PipelineClock and the FrameRing history."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from vision_v3.core.clock import ClockRecorder, PipelineSpan
from vision_v3.core.frame_ring import FrameRing
from vision_v3.core.types import StereoFrame, WorldSnapshot


def _make_snapshot(frame_id: int, arrived_ms: int, *, head_moving: bool = False) -> WorldSnapshot:
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    frame = StereoFrame(
        robot_id="robot_a",
        frame_id=frame_id,
        device_ts_ms=arrived_ms,
        received_ts_ms=arrived_ms,
        left_bgr=img,
        head_moving=head_moving,
    )
    return WorldSnapshot(robot_id="robot_a", frame=frame, arrived_ms=arrived_ms)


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


def test_frame_ring_keeps_ten_seconds_thinned_but_always_the_newest() -> None:
    ring: FrameRing[WorldSnapshot] = FrameRing(keep_ms=10_000, min_gap_ms=200)
    for i in range(20 * 15):  # 20 s at 15 FPS
        ring.push(_make_snapshot(i, 100_000 + i * 67))
        assert ring.latest().frame.frame_id == i
    newest_ms = ring.latest().arrived_ms
    kept = ring.between(0, newest_ms)
    assert 40 <= len(kept) <= 52  # about five per second instead of 150 full camera images
    assert newest_ms - 10_000 <= kept[0].arrived_ms <= newest_ms - 9_700
    assert [s.arrived_ms for s in ring.between(newest_ms - 1000, newest_ms - 500)] == [
        s.arrived_ms for s in kept if newest_ms - 1000 <= s.arrived_ms <= newest_ms - 500
    ]


def test_frame_ring_waits_for_a_frame_after_the_head_has_settled() -> None:
    async def scenario() -> None:
        ring: FrameRing[WorldSnapshot] = FrameRing()
        ring.push(_make_snapshot(1, 1000))

        async def producer() -> None:
            await asyncio.sleep(0.02)
            ring.push(_make_snapshot(2, 1300, head_moving=True))
            await asyncio.sleep(0.02)
            ring.push(_make_snapshot(3, 1600))

        task = asyncio.create_task(producer())
        still = await ring.wait_for(lambda s: s.arrived_ms >= 1200 and not s.frame.head_moving, timeout_s=0.5)
        await task
        assert still is not None and still.frame.frame_id == 3
        assert await ring.wait_for(lambda s: s.arrived_ms >= 9000, timeout_s=0.02) is None

    asyncio.run(scenario())