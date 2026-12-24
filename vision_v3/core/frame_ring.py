"""The last seconds of one robot's frames, so a question can be answered with the frame it was about.

A finished sentence reaches V3 roughly a second after the user stopped talking. By then the cup they
asked about may be back on the table, so the frame worth looking at lies several seconds back.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import Callable, Generic, TypeVar

from vision_v3.core.types import WorldSnapshot

T = TypeVar("T", bound=WorldSnapshot)


class FrameRing(Generic[T]):
    """Snapshots of the last ``keep_ms``, thinned to one per ``min_gap_ms``; the newest is always kept.

    Every snapshot holds a full camera image, so thinning is what makes ten seconds affordable.
    """

    def __init__(self, *, keep_ms: int = 10_000, min_gap_ms: int = 200) -> None:
        self._keep_ms = keep_ms
        self._min_gap_ms = min_gap_ms
        self._lock = threading.Lock()
        self._items: deque[T] = deque()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[T], Callable[[T], bool]]] = []
        self._total = 0

    def push(self, snapshot: T) -> None:
        ready: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[T]]] = []
        with self._lock:
            items = self._items
            if len(items) >= 2 and items[-1].arrived_ms - items[-2].arrived_ms < self._min_gap_ms:
                items.pop()
            items.append(snapshot)
            while snapshot.arrived_ms - items[0].arrived_ms > self._keep_ms:
                items.popleft()
            self._total += 1
            waiting = []
            for loop, fut, predicate in self._waiters:
                if fut.done():
                    continue
                if predicate(snapshot):
                    ready.append((loop, fut))
                else:
                    waiting.append((loop, fut, predicate))
            self._waiters = waiting
        for loop, fut in ready:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_resolve_future, fut, snapshot)

    def latest(self) -> T | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def between(self, start_ms: int, end_ms: int) -> list[T]:
        """Kept snapshots that arrived in this period, oldest first."""
        with self._lock:
            return [item for item in self._items if start_ms <= item.arrived_ms <= end_ms]

    def get_by_frame_id(self, frame_id: int) -> T | None:
        """Return the newest buffered snapshot matching ``frame_id``, if still in the ring."""
        with self._lock:
            return next((item for item in reversed(self._items) if item.frame.frame_id == frame_id), None)

    async def wait_for(self, predicate: Callable[[T], bool], *, timeout_s: float = 1.0) -> T | None:
        """The newest snapshot that satisfies ``predicate``, waiting for it to arrive if necessary."""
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

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "buffered": len(self._items),
                "total": self._total,
                "latest_device_ts_ms": self._items[-1].frame.device_ts_ms if self._items else 0,
            }


def _resolve_future(fut: asyncio.Future, value) -> None:
    if not fut.done():
        fut.set_result(value)
