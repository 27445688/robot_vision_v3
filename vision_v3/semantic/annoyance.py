"""Annoyance is reported only after a second look has confirmed it."""

from __future__ import annotations

MIN_APART_MS = 2_000  # seeing the same moment twice only repeats the same mistake
MAX_APART_MS = 40_000  # two refreshes, one of them without a readable face; older looks say nothing about now


class AnnoyanceCheck:
    """Remembers for one robot who looked annoyed, until another look sees something else.

    Somebody frowning at a screen is easily mistaken for being annoyed, and a robot that asks a calm
    person what is wrong does more harm than one that notices a little late.
    """

    def __init__(self) -> None:
        self._runs: dict[str, tuple[int, int]] = {}  # person -> first and last look of an unbroken run

    def may_report(self, person_id: str, emotion: str, taken_ms: int) -> bool:
        """Whether ``emotion``, seen in a picture taken at ``taken_ms``, can be passed on already."""
        runs = {p: run for p, run in self._runs.items() if abs(taken_ms - run[1]) <= MAX_APART_MS}
        first, last = runs.pop(person_id, (taken_ms, taken_ms))
        if emotion == "annoyed":
            first, last = min(first, taken_ms), max(last, taken_ms)
            runs[person_id] = (first, last)
        self._runs = runs
        return emotion != "annoyed" or last - first >= MIN_APART_MS
