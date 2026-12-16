"""Bounded Decider abstraction (inspired by Freefall's ``decide/base.py``).

Instead of prompting a slow VLM for open-ended prose on every judgment, high-frequency
social routing queries are modeled as bounded ``predicate`` / ``choice`` / ``score``
questions with calibrated probabilities and deterministic fast-path evaluation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from vision_v3.contracts.messages import AsrEvent, DeciderAnswerPayload
from vision_v3.core.types import Person3D, WorldSnapshot


@dataclass(frozen=True, slots=True)
class Question:
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: tuple[str, ...] = ()
    levels: int = 5


@dataclass(frozen=True, slots=True)
class Answer:
    name: str
    kind: Literal["predicate", "choice", "score"]
    probability: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    score: float | None = None
    latency_ms: float = 0.0
    backend: str = "hybrid_fast"

    def to_payload(self) -> DeciderAnswerPayload:
        return DeciderAnswerPayload(
            name=self.name,
            kind=self.kind,
            probability=None if self.probability is None else round(self.probability, 4),
            choice=self.choice,
            score=None if self.score is None else round(self.score, 4),
            latency_ms=round(self.latency_ms, 3),
        )


@runtime_checkable
class Decider(Protocol):
    name: str

    async def decide(
        self,
        questions: list[Question],
        *,
        asr: AsrEvent | None = None,
        snapshot: WorldSnapshot | None = None,
        active_speaker: Person3D | None = None,
        state: dict[str, Any] | None = None,
    ) -> list[Answer]: ...


def addressed_to_robot() -> Question:
    return Question(
        name="addressed_to_robot",
        kind="predicate",
        instructions=(
            "Is this utterance addressed to the desktop companion robot "
            "(as opposed to side-talk between humans or background speech)?"
        ),
    )


def deictic_target(options: list[str]) -> Question:
    return Question(
        name="deictic_target",
        kind="choice",
        instructions=(
            "The user referred to something visible (e.g. '这个', '那个', '手里'). "
            "Which candidate target are they most likely referring to?"
        ),
        options=tuple(options),
    )


def visual_relevance() -> Question:
    return Question(
        name="visual_relevance",
        kind="predicate",
        instructions="Does answering this utterance require inspecting the live camera frame?",
    )


class HybridSocialDecider:
    """Sub-millisecond multimodal decider fusing 3D facing, lip motion, DOA, and ASR text."""

    name = "hybrid_social_decider"

    def __init__(self, visual_keywords: list[str] | None = None) -> None:
        self.visual_keywords = list(
            visual_keywords
            or ["看", "这个", "那个", "手里", "拿", "桌", "穿", "衣服", "表情", "谁", "左边", "右边", "颜色", "字", "好看"]
        )

    async def decide(
        self,
        questions: list[Question],
        *,
        asr: AsrEvent | None = None,
        snapshot: WorldSnapshot | None = None,
        active_speaker: Person3D | None = None,
        state: dict[str, Any] | None = None,
    ) -> list[Answer]:
        answers: list[Answer] = []
        text = (asr.text if asr else "").strip()
        for q in questions:
            t0 = time.perf_counter()
            if q.name == "addressed_to_robot":
                prob = self._eval_addressed(text, active_speaker, snapshot)
                answers.append(
                    Answer(
                        name=q.name,
                        kind="predicate",
                        probability=prob,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        backend=self.name,
                    )
                )
            elif q.name == "visual_relevance":
                prob = self._eval_visual_relevance(text, active_speaker)
                answers.append(
                    Answer(
                        name=q.name,
                        kind="predicate",
                        probability=prob,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        backend=self.name,
                    )
                )
            elif q.name == "deictic_target":
                choice, probs = self._eval_deictic(text, q.options, active_speaker, snapshot)
                answers.append(
                    Answer(
                        name=q.name,
                        kind="choice",
                        choice=choice,
                        probabilities=probs,
                        probability=probs.get(choice) if (choice and probs) else None,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        backend=self.name,
                    )
                )
            else:
                answers.append(
                    Answer(
                        name=q.name,
                        kind=q.kind,
                        probability=0.5 if q.kind == "predicate" else None,
                        choice=q.options[0] if (q.kind == "choice" and q.options) else None,
                        score=0.0 if q.kind == "score" else None,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        backend=self.name,
                    )
                )
        return answers

    def _eval_addressed(
        self,
        text: str,
        speaker: Person3D | None,
        snapshot: WorldSnapshot | None,
    ) -> float:
        prob = 0.25
        if speaker is not None:
            if speaker.facing_robot:
                prob += 0.40
            if speaker.lip_speaking:
                prob += 0.15
            if speaker.distance_m is not None and speaker.distance_m <= 1.8:
                prob += 0.10
        elif snapshot is not None and any(p.facing_robot for p in snapshot.people):
            prob += 0.20
        if any(cue in text for cue in ("你", "看看", "帮我", "小智", "机器人")):
            prob += 0.20
        # Penalize likely human-to-human side-talk if 2+ people present and speaker is looking away
        if snapshot is not None and len(snapshot.people) >= 2 and speaker is not None and not speaker.facing_robot:
            prob -= 0.30
        return max(0.02, min(0.99, round(prob, 4)))

    def _eval_visual_relevance(self, text: str, speaker: Person3D | None) -> float:
        hits = sum(1 for kw in self.visual_keywords if kw in text)
        prob = 0.15 + min(0.75, hits * 0.30)
        if speaker is not None and (speaker.held_objects or "pointing" in speaker.gestures):
            prob = max(prob, 0.78)
        return max(0.05, min(0.99, round(prob, 4)))

    def _eval_deictic(
        self,
        text: str,
        options: tuple[str, ...],
        speaker: Person3D | None,
        snapshot: WorldSnapshot | None,
    ) -> tuple[str | None, dict[str, float]]:
        if not options:
            return None, {}
        scores: dict[str, float] = {opt: 0.1 for opt in options}
        if speaker is not None:
            for obj_label in speaker.held_objects:
                for opt in options:
                    if obj_label in opt or opt in obj_label:
                        scores[opt] += 0.65
        if "左" in text and snapshot is not None:
            for opt in options:
                if "左" in opt:
                    scores[opt] += 0.45
        if "右" in text and snapshot is not None:
            for opt in options:
                if "右" in opt:
                    scores[opt] += 0.45
        for opt in options:
            if opt in text:
                scores[opt] += 0.50
        total = sum(scores.values()) or 1.0
        probs = {k: round(v / total, 4) for k, v in scores.items()}
        best = max(probs, key=lambda k: probs[k])
        return best, probs
