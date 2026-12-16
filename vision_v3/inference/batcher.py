"""Dynamic micro-batcher with dedicated worker thread and static TRT bucket selection.

Engineering principles incorporated:
1. Dedicated worker thread per independent GPU branch (avoids single-thread CPU kernel
   dispatch serialization observed in multi-branch TensorRT benchmarks).
2. Explicit static batch buckets (e.g. 1, 4, 8, 16) so TensorRT engines stay on optimal
   compiled profiles without dynamic-shape recompilation overhead.
3. Exact per-item queue wait and inference timings returned for 6-stage clock attribution.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Generic, Sequence, TypeVar

TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


@dataclass(frozen=True, slots=True)
class BatchResult(Generic[TOut]):
    value: TOut
    queue_wait_ms: float
    infer_ms: float
    actual_batch: int
    bucket_size: int


@dataclass(slots=True)
class _Envelope(Generic[TIn, TOut]):
    item: TIn
    enqueued_mono: float
    loop: asyncio.AbstractEventLoop | None
    async_future: asyncio.Future[BatchResult[TOut]] | None
    sync_event: threading.Event | None
    sync_result: BatchResult[TOut] | None = None
    sync_error: BaseException | None = None


def choose_bucket(actual_size: int, buckets: Sequence[int]) -> int:
    for bucket in buckets:
        if bucket >= actual_size:
            return bucket
    return buckets[-1]


class DynamicMicroBatcher(Generic[TIn, TOut]):
    """Coalesces concurrent robot requests into bucketed GPU forward passes."""

    def __init__(
        self,
        name: str,
        fn: Callable[[list[TIn], int], list[TOut]],
        *,
        buckets: Sequence[int] = (1, 4, 8, 16),
        max_wait_ms: float = 6.0,
        max_queue_size: int = 128,
    ) -> None:
        if not buckets or any(b < 1 for b in buckets):
            raise ValueError("buckets must be non-empty positive integers")
        self.name = name
        self._fn = fn
        self.buckets = tuple(sorted(set(int(b) for b in buckets)))
        self.max_batch = self.buckets[-1]
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)
        self._queue: queue.Queue[_Envelope[TIn, TOut] | None] = queue.Queue(
            maxsize=max(1, int(max_queue_size))
        )
        self._stop = threading.Event()
        self._stats_lock = threading.Lock()
        self._total_items = 0
        self._total_batches = 0
        self._dropped = 0
        self._bucket_counts: Counter[int] = Counter()
        self._last_infer_ms = 0.0
        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"gpu-batcher-{name}",
            daemon=True,
        )
        self._thread.start()

    async def submit(self, item: TIn) -> BatchResult[TOut]:
        if self._stop.is_set():
            raise RuntimeError(f"batcher {self.name} is closed")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[BatchResult[TOut]] = loop.create_future()
        env: _Envelope[TIn, TOut] = _Envelope(
            item=item,
            enqueued_mono=time.perf_counter(),
            loop=loop,
            async_future=fut,
            sync_event=None,
        )
        try:
            self._queue.put_nowait(env)
        except queue.Full as exc:
            with self._stats_lock:
                self._dropped += 1
            raise RuntimeError(f"batcher {self.name} queue full") from exc
        return await fut

    def submit_sync(self, item: TIn, *, timeout_s: float = 5.0) -> BatchResult[TOut]:
        if self._stop.is_set():
            raise RuntimeError(f"batcher {self.name} is closed")
        done = threading.Event()
        env: _Envelope[TIn, TOut] = _Envelope(
            item=item,
            enqueued_mono=time.perf_counter(),
            loop=None,
            async_future=None,
            sync_event=done,
        )
        try:
            self._queue.put_nowait(env)
        except queue.Full as exc:
            with self._stats_lock:
                self._dropped += 1
            raise RuntimeError(f"batcher {self.name} queue full") from exc
        if not done.wait(timeout=timeout_s):
            raise TimeoutError(f"batcher {self.name} timed out after {timeout_s}s")
        if env.sync_error is not None:
            raise env.sync_error
        assert env.sync_result is not None
        return env.sync_result

    def close(self, timeout_s: float = 2.0) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def stats(self) -> dict[str, object]:
        with self._stats_lock:
            avg_batch = self._total_items / self._total_batches if self._total_batches else 0.0
            return {
                "name": self.name,
                "buckets": list(self.buckets),
                "queue_depth": self._queue.qsize(),
                "total_items": self._total_items,
                "total_batches": self._total_batches,
                "avg_batch_size": round(avg_batch, 2),
                "dropped": self._dropped,
                "last_infer_ms": round(self._last_infer_ms, 3),
                "bucket_histogram": dict(self._bucket_counts),
            }

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if first is None:
                return
            batch: list[_Envelope[TIn, TOut]] = [first]
            deadline = time.perf_counter() + self.max_wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop.set()
                    break
                batch.append(nxt)

            batch_start = time.perf_counter()
            bucket = choose_bucket(len(batch), self.buckets)
            items = [env.item for env in batch]
            try:
                outputs = self._fn(items, bucket)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"batcher {self.name} output mismatch: expected {len(batch)}, got {len(outputs)}"
                    )
                infer_ms = (time.perf_counter() - batch_start) * 1000.0
                with self._stats_lock:
                    self._total_items += len(batch)
                    self._total_batches += 1
                    self._bucket_counts[bucket] += 1
                    self._last_infer_ms = infer_ms
                for env, out in zip(batch, outputs):
                    queue_wait_ms = max(0.0, (batch_start - env.enqueued_mono) * 1000.0)
                    result = BatchResult(
                        value=out,
                        queue_wait_ms=round(queue_wait_ms, 3),
                        infer_ms=round(infer_ms, 3),
                        actual_batch=len(batch),
                        bucket_size=bucket,
                    )
                    self._deliver_result(env, result)
            except BaseException as exc:
                for env in batch:
                    self._deliver_error(env, exc)

    @staticmethod
    def _deliver_result(env: _Envelope[TIn, TOut], result: BatchResult[TOut]) -> None:
        if env.async_future is not None and env.loop is not None:
            if not env.loop.is_closed():
                env.loop.call_soon_threadsafe(_set_result, env.async_future, result)
        elif env.sync_event is not None:
            env.sync_result = result
            env.sync_event.set()

    @staticmethod
    def _deliver_error(env: _Envelope[TIn, TOut], exc: BaseException) -> None:
        if env.async_future is not None and env.loop is not None:
            if not env.loop.is_closed():
                env.loop.call_soon_threadsafe(_set_exception, env.async_future, exc)
        elif env.sync_event is not None:
            env.sync_error = exc
            env.sync_event.set()


def _set_result(fut: asyncio.Future, value) -> None:
    if not fut.done():
        fut.set_result(value)


def _set_exception(fut: asyncio.Future, exc: BaseException) -> None:
    if not fut.done():
        fut.set_exception(exc)
