"""Tests for 6-stage PipelineClock and the FrameRing history."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from vision_v3.config import GalleryConfig, ServerConfig, ServiceConfig
from vision_v3.core.clock import ClockRecorder, PipelineSpan
from vision_v3.core.frame_ring import FrameRing
from vision_v3.core.types import StereoFrame, WorldSnapshot
from vision_v3.session.manager import SessionManager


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


def test_clock_log_stays_below_its_limit_and_keeps_the_newest_lines(tmp_path: Path) -> None:
    log_file = tmp_path / "clock.jsonl"
    recorder = ClockRecorder(log_file, max_log_mb=0.004)
    for frame_id in range(200):  # about ten times as much as fits
        recorder.commit(PipelineSpan("robot_a", frame_id))
        files = sorted(tmp_path.iterdir())
        assert sum(f.stat().st_size for f in files) <= 4000 + 200  # one line more at most
    assert [f.name for f in files] == ["clock.jsonl", "clock.jsonl.1"]
    lines = (files[1].read_text(encoding="utf-8") + files[0].read_text(encoding="utf-8")).splitlines()
    kept = [json.loads(line)["frame_id"] for line in lines]
    assert kept == list(range(kept[0], 200)) and len(kept) >= 10  # without a gap

    service = ServiceConfig(clock_log_path=str(tmp_path / "other.jsonl"), clock_log_max_mb=3)
    manager = SessionManager(ServerConfig(service=service, gallery=GalleryConfig(path=str(tmp_path / "faces"))))
    assert manager.clock_recorder._max_log_bytes == 3_000_000
    manager.close()


def test_a_log_that_cannot_be_written_does_not_stop_the_frame(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = ClockRecorder(tmp_path / "clock.jsonl")
    (tmp_path / "clock.jsonl").mkdir()  # as good as a full disk
    for frame_id in range(3):
        assert recorder.commit(PipelineSpan("robot_a", frame_id))["frame_id"] == frame_id
    assert recorder.summary()["total_ms"]["count"] == 3
    assert caplog.text.count("cannot write") == 1  # said once, not for every frame
    (tmp_path / "clock.jsonl").rmdir()
    recorder.commit(PipelineSpan("robot_a", 3))
    assert json.loads((tmp_path / "clock.jsonl").read_text(encoding="utf-8"))["frame_id"] == 3
    (tmp_path / "clock.jsonl").unlink()
    (tmp_path / "clock.jsonl").mkdir()
    recorder.commit(PipelineSpan("robot_a", 4))
    assert caplog.text.count("cannot write") == 2  # it had worked in between, so this is news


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