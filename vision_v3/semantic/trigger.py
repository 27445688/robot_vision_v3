"""Event-driven & ASR-driven semantic trigger policy (eliminates wasteful 1Hz VLM polling)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vision_v3.config import SemanticTriggerThresholds
from vision_v3.contracts.messages import AsrEvent, VisionDirective
from vision_v3.core.types import WorldSnapshot

_URGENT_EVENT_PREFIX = "person_waving:"
_HAND_RAISED_PREFIX = "hand_raised:"
_TRIGGER_EVENT_PREFIXES = (
    _URGENT_EVENT_PREFIX,
    "expression_changed:",
    "person_entered:",
    "person_passing:",
    "object_presented:",
    _HAND_RAISED_PREFIX,
    "speaker_changed:",
)


@dataclass(frozen=True, slots=True)
class SemanticTriggerDecision:
    should_run: bool
    trigger: Literal["asr", "scene_change", "directive", "heartbeat"] | None = None
    reason: str = ""
    utterance_id: str | None = None
    request_id: str | None = None
    events: tuple[str, ...] = ()  # events this call answers, some possibly raised on earlier frames


class SemanticTriggerPolicy:
    """Decides when to invoke the unified VLM pool per robot."""

    def __init__(self) -> None:
        self._last_vlm_ms: int = 0
        self._last_hand_raised_vlm_ms: int = -10**9
        self._partial_utterance_id: str | None = None
        self._final_utterance_id: str | None = None
        self._pending_events: list[str] = []  # raised, but no VLM call has covered them yet
        self._handled_events: dict[str, int] = {}  # event -> last device_ts_ms at which it was seen

    def evaluate_asr(
        self,
        asr: AsrEvent,
        *,
        now_ms: int,
        thresholds: SemanticTriggerThresholds,
        commit: bool = True,
    ) -> SemanticTriggerDecision:
        """Analyse every final sentence once, plus at most one visual partial ahead of it."""
        text = asr.text.strip()
        if len(text) < thresholds.asr_min_chars:
            return SemanticTriggerDecision(False, reason="asr_too_short")
        if self.is_finalized(asr.utterance_id):
            return SemanticTriggerDecision(False, reason="asr_duplicate")
        if not asr.is_final:
            if asr.utterance_id == self._partial_utterance_id:
                return SemanticTriggerDecision(False, reason="partial_asr_already_triggered")
            # Only pre-trigger on partial ASR when it contains explicit visual deictic keywords
            if not any(kw in text for kw in thresholds.visual_trigger_keywords):
                return SemanticTriggerDecision(False, reason="partial_asr_non_visual")
        if commit:
            if asr.is_final:
                self._final_utterance_id = asr.utterance_id
            else:
                self._partial_utterance_id = asr.utterance_id
            self._last_vlm_ms = now_ms
        return SemanticTriggerDecision(
            True,
            trigger="asr",
            reason="asr_visual_analysis",
            utterance_id=asr.utterance_id,
        )

    def is_finalized(self, utterance_id: str) -> bool:
        """True once the complete sentence of ``utterance_id`` has been accepted for analysis."""
        return utterance_id == self._final_utterance_id

    def evaluate_directive(self, directive: VisionDirective, *, now_ms: int) -> SemanticTriggerDecision:
        if directive.action != "ask_vision":
            return SemanticTriggerDecision(False, reason="not_ask_vision")
        self._last_vlm_ms = now_ms
        return SemanticTriggerDecision(
            True,
            trigger="directive",
            reason="explicit_ask_vision",
            request_id=directive.request_id,
        )

    def evaluate_frame(
        self,
        snapshot: WorldSnapshot,
        events: list[str],
        *,
        thresholds: SemanticTriggerThresholds,
        busy: bool = False,
    ) -> SemanticTriggerDecision:
        """Wake the VLM once per event occurrence, not once per frame on which it is still visible.

        ``events`` describes the current frame, so an ongoing wave, raised hand or held object is
        listed on every frame. ``busy`` means the previous frame-driven call is still running: events
        then stay pending until it finishes, while a heartbeat is skipped instead of queued.
        """
        now_ms = snapshot.frame.device_ts_ms
        elapsed = now_ms - self._last_vlm_ms
        self._track_events(snapshot, events, now_ms, thresholds.event_rearm_ms)

        if self._pending_events:
            # Waving is an urgent social greeting trigger with shorter debounce (400ms)
            urgent = next((e for e in self._pending_events if e.startswith(_URGENT_EVENT_PREFIX)), None)
            only_hand_raised = all(e.startswith(_HAND_RAISED_PREFIX) for e in self._pending_events)
            debounce_ms = thresholds.min_event_interval_ms
            if urgent is not None:
                debounce_ms = min(400, debounce_ms)
            hand_raised_ok = (
                not only_hand_raised
                or (now_ms - self._last_hand_raised_vlm_ms) >= thresholds.hand_raised_vlm_cooldown_ms
            )
            if elapsed >= debounce_ms and hand_raised_ok:
                if busy:
                    return SemanticTriggerDecision(False, reason="semantic_inflight")
                if any(e.startswith(_HAND_RAISED_PREFIX) for e in self._pending_events):
                    self._last_hand_raised_vlm_ms = now_ms
                return self._fire_frame("scene_change", urgent or self._pending_events[0], now_ms)
        if snapshot.people and elapsed >= thresholds.heartbeat_interval_ms:
            if busy:
                self._last_vlm_ms = now_ms
                return SemanticTriggerDecision(False, reason="semantic_inflight")
            return self._fire_frame("heartbeat", "presence_heartbeat", now_ms)
        return SemanticTriggerDecision(False, reason="idle_no_trigger")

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
            if not event.startswith(_TRIGGER_EVENT_PREFIXES):
                continue
            if event in self._handled_events:
                self._handled_events[event] = now_ms
            elif event not in self._pending_events:
                self._pending_events.append(event)
        # Event format is "<kind>:<person_id>[:<detail>]"; nobody is left to describe once they are gone
        visible = {p.person_id for p in snapshot.people}
        kept: list[str] = []
        for e in self._pending_events:
            parts = e.split(":", 2)
            if len(parts) < 2 or parts[1] in visible:
                kept.append(e)
        self._pending_events = kept

    def _fire_frame(
        self, trigger: Literal["scene_change", "heartbeat"], reason: str, now_ms: int
    ) -> SemanticTriggerDecision:
        fired = tuple(self._pending_events)
        self._pending_events = []
        self._handled_events.update(dict.fromkeys(fired, now_ms))
        self._last_vlm_ms = now_ms
        return SemanticTriggerDecision(True, trigger=trigger, reason=reason, events=fired)
