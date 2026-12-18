"""Source-clock-aligned async/thread-safe FrameRing (inspired by Freefall's FrameRing).

Solves a critical robotics bug: when the robot turns its head or receives an ASR
utterance at ``after_device_ts_ms``, slow VLM / verification consumers MUST wait
for a frame physically captured AFTER that timestamp (and after head motion settles),
never evaluating stale frames still draining through the network.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from typing import Callable, Generic, TypeVar

from vision_v3.core.types import WorldSnapshot

T = TypeVar("T", bound=WorldSnapshot)


class FrameRing(Generic[T]):
    """Bounded per-robot ring of WorldSnapshots with async predicate wakeups."""

    def __init__(self, maxlen: int = 32) -> None:
        self._lock = threading.Lock()
        self._items: deque[T] = deque(maxlen=max(2, int(maxlen)))
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[T], Callable[[T], bool]]] = []
        self._dropped = 0
        self._total = 0

    def push(self, snapshot: T) -> None:
        ready: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[T]]] = []
        with self._lock:
            if len(self._items) == self._items.maxlen:
                self._dropped += 1
            self._items.append(snapshot)
            self._total += 1
            remaining = []
            for loop, fut, predicate in self._waiters:
                if fut.done():
                    continue
                matched = False
                try:
                    matched = bool(predicate(snapshot))
                except Exception:
                    matched = False
                if matched:
                    ready.append((loop, fut))
                else:
                    remaining.append((loop, fut, predicate))
            self._waiters = remaining
        for loop, fut in ready:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_resolve_future, fut, snapshot)

    def latest(self) -> T | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def get_by_frame_id(self, frame_id: int) -> T | None:
        """Return the newest buffered snapshot matching ``frame_id``, if still in the ring."""
        with self._lock:
            for item in reversed(self._items):
                if item.frame.frame_id == frame_id:
                    return item
        return None

    def shows_after(self, min_device_ts_ms: int, *, require_head_still: bool = False) -> T | None:
        """Return newest snapshot captured at or after ``min_device_ts_ms``."""
        with self._lock:
            for item in reversed(self._items):
                if item.frame.device_ts_ms < min_device_ts_ms:
                    break
                if require_head_still and item.frame.head_moving:
                    continue
                return item
        return None

    async def wait_for(
        self,
        predicate: Callable[[T], bool],
        *,
        timeout_s: float = 1.0,
    ) -> T | None:
        """Return immediately if an existing buffered item satisfies ``predicate`` or await arrival."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[T] = loop.create_future()
        with self._lock:
            for item in reversed(self._items):
                if predicate(item):
                    return item
            self._waiters.append((loop, fut, predicate))
        try:
            return await asyncio.wait_for(fut, timeout=max(0.01, float(timeout_s)))
        except asyncio.TimeoutError:
            with self._lock:
                self._waiters = [w for w in self._waiters if w[1] is not fut]
            return None

    async def wait_after(
        self,
        min_device_ts_ms: int,
        *,
        require_head_still: bool = True,
        timeout_s: float = 0.6,
    ) -> T | None:
        """Await the first snapshot whose embedded capture clock is >= ``min_device_ts_ms``."""
        return await self.wait_for(
            lambda snap: snap.frame.device_ts_ms >= min_device_ts_ms
            and (not require_head_still or not snap.frame.head_moving),
            timeout_s=timeout_s,
        )

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "buffered": len(self._items),
                "total": self._total,
                "dropped": self._dropped,
                "latest_device_ts_ms": self._items[-1].frame.device_ts_ms if self._items else 0,
            }


def _resolve_future(fut: asyncio.Future, value) -> None:
    if not fut.done():
        fut.set_result(value)
