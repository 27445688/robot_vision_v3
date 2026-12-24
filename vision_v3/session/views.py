"""Which remembered frame shows best what the user was talking about."""

from __future__ import annotations

import numpy as np

from vision_v3.core.types import WorldSnapshot


def image_sharpness(bgr: np.ndarray) -> float:
    """Variance of the Laplacian on a small grey copy; drops sharply while the head or a hand moves."""
    step = max(1, bgr.shape[1] // 320)
    green = bgr[:, :, 1] if bgr.ndim == 3 else bgr  # close enough to brightness, and much cheaper
    grey = green[::step, ::step].astype(np.float32)
    laplacian = (
        4.0 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    )
    return float(laplacian.var()) if laplacian.size else 0.0


def who_was_speaking(views: list[WorldSnapshot]) -> str | None:
    """The person whose lips moved most over these frames, if anyone's did."""
    scores: dict[str, float] = {}
    for view in views:
        for person in view.people:
            if person.lip_speaking and person.lip_activity is not None:
                scores[person.person_id] = scores.get(person.person_id, 0.0) + person.lip_activity.score
    return max(scores, key=lambda pid: scores[pid]) if scores else None


def choose_view(views: list[WorldSnapshot], speaker_id: str | None = None) -> WorldSnapshot | None:
    """Prefer something in the speaker's hand, then their face, then a sharp picture, then a later one."""
    candidates = [view for view in views if not view.frame.head_moving] or views
    if not candidates:
        return None
    sharpest = max(view.sharpness for view in candidates) or 1.0
    first_ms = candidates[0].arrived_ms
    span_ms = max(1, candidates[-1].arrived_ms - first_ms)

    def score(view: WorldSnapshot) -> float:
        speaker = view.find_person(speaker_id) if speaker_id else None
        people = [speaker] if speaker is not None else view.people
        return (
            2.0 * any(p.held_objects for p in people)
            + 1.0 * any(p.facing_robot for p in people)
            + view.sharpness / sharpest
            + 0.5 * (view.arrived_ms - first_ms) / span_ms
        )

    return max(candidates, key=score)
