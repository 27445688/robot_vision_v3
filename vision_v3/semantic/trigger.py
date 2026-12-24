"""Decides when the large model looks at the picture."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from vision_v3.config import SemanticTriggerThresholds
from vision_v3.contracts.messages import AsrEvent
from vision_v3.core.types import WorldSnapshot

# Changes worth a new description or a new emotion. Everything else (speaker changes, raised hands,
# blinks, people leaving) is reported as an event without waking the large model.
_TRIGGER_EVENT_PREFIXES = (
    "person_waving:",
    "expression_changed:",
    "person_entered:",
    "person_passing:",
    "object_presented:",
)


def _worth_a_look(event: str) -> bool:
    return event.startswith(_TRIGGER_EVENT_PREFIXES) and not event.endswith(":eyes_closed")


@dataclass(frozen=True, slots=True)
class SemanticTriggerDecision:
    should_run: bool
    trigger: Literal["asr", "scene_change", "heartbeat"] | None = None
    reason: str = ""
    events: tuple[str, ...] = ()  # events this look answers, some possibly raised on earlier frames


class SemanticTriggerPolicy:
    """One look per finished sentence, plus background looks for changes and a slow refresh."""

    def __init__(self) -> None:
        self._last_look_ms: int | None = None
        self._answered: deque[str] = deque(maxlen=32)
        self._pending_events: list[str] = []  # raised, but no look has covered them yet
        self._handled_events: dict[str, int] = {}  # event -> last device_ts_ms at which it was seen

    def question_asked(self, now_ms: int) -> None:
        """An answer describes the scene as well, so it restarts the background interval."""
        self._last_look_ms = now_ms

    def evaluate_asr(self, asr: AsrEvent, *, thresholds: SemanticTriggerThresholds) -> SemanticTriggerDecision:
        """Look for every finished sentence, whatever it is about.

        Guessing from keywords which sentences need the camera missed one in ten that did. A look
        too many costs one short call; a look too few leaves the user without an answer.
        """
        if not asr.is_final:
            return SemanticTriggerDecision(False, reason="asr_not_final")
        if len(asr.text.strip()) < thresholds.asr_min_chars:
            return SemanticTriggerDecision(False, reason="asr_too_short")
        if asr.utterance_id in self._answered:
            return SemanticTriggerDecision(False, reason="asr_duplicate")
        self._answered.append(asr.utterance_id)
        return SemanticTriggerDecision(True, trigger="asr", reason="asr_final")

    def evaluate_frame(
        self,
        snapshot: WorldSnapshot,
        events: list[str],
        *,
        thresholds: SemanticTriggerThresholds,
        busy: bool = False,
    ) -> SemanticTriggerDecision:
        """Wake the large model once per event occurrence, not once per frame on which it is visible.

        ``events`` describes the current frame, so an ongoing wave or a held object is listed on
        every frame. While ``busy``, events stay pending and are covered by the next look.
        """
        now_ms = snapshot.frame.device_ts_ms
        self._track_events(snapshot, events, now_ms, thresholds.event_rearm_ms)
        since_last = float("inf")
        if self._last_look_ms is not None and now_ms >= self._last_look_ms:  # else the clock was reset
            since_last = now_ms - self._last_look_ms

        if self._pending_events and since_last >= thresholds.min_event_interval_ms:
            trigger, reason = "scene_change", self._pending_events[0]
        elif snapshot.people and since_last >= thresholds.heartbeat_interval_ms:
            trigger, reason = "heartbeat", "refresh"
        else:
            return SemanticTriggerDecision(False, reason="nothing_new")
        if busy:
            return SemanticTriggerDecision(False, reason="busy")
        fired = tuple(self._pending_events)
        self._pending_events = []
        self._handled_events.update(dict.fromkeys(fired, now_ms))
        self._last_look_ms = now_ms
        return SemanticTriggerDecision(True, trigger=trigger, reason=reason, events=fired)

    def _track_events(
        self, snapshot: WorldSnapshot, events: list[str], now_ms: int, rearm_ms: int
    ) -> None:
        """Queue new occurrences; a handled event only counts as new after ``rearm_ms`` of absence.

        The absence window keeps detector flicker (a cup lost for a few frames) from looking like a
        new event. ``abs`` re-arms events after a device clock reset instead of muting them.
        """
        self._handled_events = {
            event: seen_ms
            for event, seen_ms in self._handled_events.items()
            if abs(now_ms - seen_ms) <= rearm_ms
        }
        for event in events:
            if not _worth_a_look(event):
                continue
            if event in self._handled_events:
                self._handled_events[event] = now_ms
            elif event not in self._pending_events:
                self._pending_events.append(event)
        # Event format is "<kind>:<person_id>[:<detail>]"; nobody is left to describe once they are gone
        visible = {p.person_id for p in snapshot.people}
        self._pending_events = [e for e in self._pending_events if e.split(":", 2)[1] in visible]
