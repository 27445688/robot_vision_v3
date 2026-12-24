"""At most one large-model look per robot at any time."""

from __future__ import annotations

import asyncio
from typing import Any, Coroutine, Generic, TypeVar

T = TypeVar("T")


class LookSlot(Generic[T]):
    """Starting a look cancels the one still running, so an outdated answer can never arrive last.

    Callers that must not interrupt (background refreshes) check ``busy`` first.
    """

    def __init__(self) -> None:
        self._task: asyncio.Task[T] | None = None
        self._question = False

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def answering(self) -> bool:
        """Somebody is waiting for the running look, so only another question may replace it."""
        return self.busy and self._question

    def start(self, look: Coroutine[Any, Any, T], *, question: bool = False) -> asyncio.Task[T]:
        if self._task is not None:
            self._task.cancel()
        self._question = question
        self._task = asyncio.ensure_future(look)
        return self._task

    async def result(self, task: asyncio.Task[T]) -> T | None:
        """The look's result, or None if a newer look replaced it."""
        try:
            return await task
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if self._task is task or (caller is not None and caller.cancelling()):
                raise  # the caller itself is being cancelled
            return None

    def take(self) -> asyncio.Task[T] | None:
        """Hand over the running task for shutdown."""
        task, self._task = self._task, None
        return task
