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
# Over within a second or two. They are looked at right away, on the frame that shows them: by the
# time a later look came round, the hand would be down and the passer-by gone.
_URGENT_EVENT_PREFIXES = ("person_waving:", "person_passing:")
_URGENT_EXPIRES_MS = 5_000  # after that it is no longer news
# Can wait for its turn, but is gone by then: it is looked at on the frame that shows it as well
_FLEETING_EVENT_PREFIX = "expression_changed:"


def words_only(text: str) -> str:
    """The text without punctuation and spaces: recognisers add those only when a sentence is complete."""
    return "".join(filter(str.isalnum, text))


def _worth_a_look(event: str) -> bool:
    return event.startswith(_TRIGGER_EVENT_PREFIXES) and not event.endswith(":eyes_closed")


def _urgent(event: str) -> bool:
    return event.startswith(_URGENT_EVENT_PREFIXES)


def _person_of(event: str) -> str:
    return event.split(":", 2)[1]  # "<kind>:<person_id>[:<detail>]"


def _since(earlier_ms: int | None, now_ms: int) -> float:
    if earlier_ms is None or now_ms < earlier_ms:  # never, or the clock was reset
        return float("inf")
    return now_ms - earlier_ms


@dataclass(frozen=True, slots=True)
class SemanticTriggerDecision:
    should_run: bool
    trigger: Literal["asr", "scene_change", "heartbeat"] | None = None
    reason: str = ""
    events: tuple[str, ...] = ()  # events this look answers, some possibly raised on earlier frames
    view: WorldSnapshot | None = None  # the frame to look at


class SemanticTriggerPolicy:
    """One look per finished sentence, plus background looks for changes and a slow refresh."""

    def __init__(self) -> None:
        self._last_look_ms: int | None = None
        self._last_urgent_ms: int | None = None
        self._answered: deque[str] = deque(maxlen=32)
        # Both map an event to the frame that raised it
        self._pending: dict[str, WorldSnapshot] = {}  # no look has covered them yet
        self._running: dict[str, WorldSnapshot] = {}  # covered by the background look in progress
        self._handled_events: dict[str, int] = {}  # event -> last device_ts_ms at which it was seen

    def background_finished(self) -> None:
        """The background look finished normally, so its events are no longer in flight."""
        self._running = {}

    def question_asked(self, *, interrupted_background: bool = True) -> None:
        """A background look that a question interrupts is made up for only if it was about something urgent."""
        if interrupted_background:
            interrupted = {event: seen_in for event, seen_in in self._running.items() if _urgent(event)}
            self._pending = {**interrupted, **self._pending}
        self._running = {}

    def shown_to_model(self, events: list[str], now_ms: int) -> None:
        """The answer to a question describes the scene as well: the events on its frame need no look of
        their own, and the background interval starts again.

        ``now_ms`` is the newest frame's time. The one chosen for the question may be much older.
        """
        self._last_look_ms = now_ms
        for event in events:
            if self._pending.pop(event, None) is not None:
                self._handled_events[event] = now_ms

    def evaluate_asr(self, asr: AsrEvent, *, thresholds: SemanticTriggerThresholds) -> SemanticTriggerDecision:
        """Look for every finished sentence, whatever it is about.

        Guessing from keywords which sentences need the camera missed one in ten that did. A look
        too many costs one short call; a look too few leaves the user without an answer.
        """
        if not asr.is_final:
            return SemanticTriggerDecision(False, reason="asr_not_final")
        # Counting the full stop, “嗯。” took the place of the question that was being answered
        if len(words_only(asr.text)) < thresholds.asr_min_chars:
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
        interruptible: bool = False,
    ) -> SemanticTriggerDecision:
        """Wake the large model once per event occurrence, not once per frame on which it is visible.

        ``events`` describes the current frame, so an ongoing wave or a held object is listed on
        every frame. While ``busy``, events stay pending and are covered by the next look; only
        something urgent may take over, and only while it is a background look that is running
        (``interruptible``).
        """
        now_ms = snapshot.frame.device_ts_ms
        if not interruptible:
            self._running = {}
        self._track_events(snapshot, events, now_ms, thresholds.event_rearm_ms)

        urgent = next(filter(_urgent, self._pending), None)
        if urgent is not None:
            free = not busy or (interruptible and not any(map(_urgent, self._running)))
            if not free or _since(self._last_urgent_ms, now_ms) < thresholds.urgent_event_interval_ms:
                return SemanticTriggerDecision(False, reason="busy")
            self._last_urgent_ms = now_ms
            return self._start(now_ms, "scene_change", urgent, self._pending[urgent])

        since_last = _since(self._last_look_ms, now_ms)
        if self._pending and since_last >= thresholds.min_event_interval_ms:
            trigger, reason = "scene_change", next(iter(self._pending))
        elif snapshot.people and since_last >= thresholds.heartbeat_interval_ms:
            trigger, reason = "heartbeat", "refresh"
        else:
            return SemanticTriggerDecision(False, reason="nothing_new")
        if busy:
            return SemanticTriggerDecision(False, reason="busy")
        fleeting = (seen_in for event, seen_in in self._pending.items() if event.startswith(_FLEETING_EVENT_PREFIX))
        view = next(fleeting, snapshot)
        if not 0 <= now_ms - view.frame.device_ts_ms <= _URGENT_EXPIRES_MS:
            view = snapshot
        return self._start(now_ms, trigger, reason, view)

    def _start(
        self, now_ms: int, trigger: Literal["scene_change", "heartbeat"], reason: str, view: WorldSnapshot
    ) -> SemanticTriggerDecision:
        """Cover every waiting event whose person is in ``view``, those of an interrupted look included."""
        waiting = {**self._running, **self._pending}
        visible = {p.person_id for p in view.people}
        self._running = {event: seen_in for event, seen_in in waiting.items() if _person_of(event) in visible}
        self._pending = {event: seen_in for event, seen_in in waiting.items() if event not in self._running}
        self._handled_events.update(dict.fromkeys(self._running, now_ms))
        self._last_look_ms = now_ms
        fired = sorted(self._running, key=lambda event: event != reason)  # what caused the look comes first
        return SemanticTriggerDecision(True, trigger=trigger, reason=reason, events=tuple(fired), view=view)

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
            else:
                self._pending.setdefault(event, snapshot)
        # Nobody is left to describe once they are gone, unless it is about how they went
        visible = {p.person_id for p in snapshot.people}
        self._pending = {
            event: seen_in
            for event, seen_in in self._pending.items()
            if (
                abs(now_ms - seen_in.frame.device_ts_ms) <= _URGENT_EXPIRES_MS
                if _urgent(event)
                else _person_of(event) in visible
            )
        }
