"""Event-driven & ASR-driven semantic trigger policy (eliminates wasteful 1Hz VLM polling)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vision_v3.config import SemanticTriggerThresholds
from vision_v3.contracts.messages import AsrEvent, VisionDirective
from vision_v3.core.types import WorldSnapshot


@dataclass(frozen=True, slots=True)
class SemanticTriggerDecision:
    should_run: bool
    trigger: Literal["asr", "scene_change", "directive", "heartbeat"] | None = None
    reason: str = ""
    utterance_id: str | None = None
    request_id: str | None = None


class SemanticTriggerPolicy:
    """Decides when to invoke the unified Qwen3-VL pool per robot."""

    def __init__(self) -> None:
        self._last_vlm_ms: int = 0
        self._last_hand_raised_vlm_ms: int = -10**9
        self._last_utterance_id: str | None = None

    def evaluate_asr(
        self,
        asr: AsrEvent,
        *,
        now_ms: int,
        thresholds: SemanticTriggerThresholds,
        commit: bool = True,
    ) -> SemanticTriggerDecision:
        text = asr.text.strip()
        if len(text) < thresholds.asr_min_chars:
            return SemanticTriggerDecision(False, reason="asr_too_short")
        if asr.utterance_id == self._last_utterance_id and asr.is_final:
            return SemanticTriggerDecision(False, reason="asr_duplicate")
        if not asr.is_final:
            # Only pre-trigger on partial ASR when it contains explicit visual deictic keywords
            if not any(kw in text for kw in thresholds.visual_trigger_keywords):
                return SemanticTriggerDecision(False, reason="partial_asr_non_visual")
        if commit:
            self._last_utterance_id = asr.utterance_id
            self._last_vlm_ms = now_ms
        return SemanticTriggerDecision(
            True,
            trigger="asr",
            reason="asr_visual_analysis",
            utterance_id=asr.utterance_id,
        )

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
    ) -> SemanticTriggerDecision:
        now_ms = snapshot.frame.device_ts_ms
        elapsed = now_ms - self._last_vlm_ms
        # Waving is an urgent social greeting trigger with shorter debounce (400ms)
        urgent = [e for e in events if e.startswith("person_waving:")]
        if urgent and elapsed >= min(400, thresholds.min_event_interval_ms):
            self._last_vlm_ms = now_ms
            return SemanticTriggerDecision(True, trigger="scene_change", reason=urgent[0])
        significant = [
            e
            for e in events
            if e.startswith(
                (
                    "expression_changed:",
                    "person_entered:",
                    "person_passing:",
                    "object_presented:",
                    "speaker_changed:",
                )
            )
        ]
        if significant and elapsed >= thresholds.min_event_interval_ms:
            self._last_vlm_ms = now_ms
            return SemanticTriggerDecision(True, trigger="scene_change", reason=significant[0])
        raised = [e for e in events if e.startswith("hand_raised:")]
        if (
            raised
            and elapsed >= thresholds.min_event_interval_ms
            and (now_ms - self._last_hand_raised_vlm_ms) >= thresholds.hand_raised_vlm_cooldown_ms
        ):
            self._last_vlm_ms = now_ms
            self._last_hand_raised_vlm_ms = now_ms
            return SemanticTriggerDecision(True, trigger="scene_change", reason=raised[0])
        if snapshot.people and elapsed >= thresholds.heartbeat_interval_ms:
            self._last_vlm_ms = now_ms
            return SemanticTriggerDecision(True, trigger="heartbeat", reason="presence_heartbeat")
        return SemanticTriggerDecision(False, reason="idle_no_trigger")
