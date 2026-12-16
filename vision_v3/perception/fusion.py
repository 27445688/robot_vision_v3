"""Upgraded v2 Person-Face Fusion + OSNet Body ReID + Multi-Frame Identity Voting.

Reuses v2's proven ambiguity-rejecting 1-to-1 face-to-body scoring and turn-away
identity hold, and upgrades it with:
  1. Multi-frame identity vote window per track (prevents single-frame false IDs)
  2. Body appearance ReID embedding memory (re-identifies people after turning away,
     crowd occlusion, or briefly leaving and re-entering the camera view)
  3. Strict same-frame uniqueness (never assigns the same name to two people in one frame)
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from vision_v3.config import IdentityThresholds
from vision_v3.core.types import Box, FaceObservation, Person3D


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.size == 0 or a.shape != b.shape:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return -1.0
    return float(np.dot(a, b) / denom)


@dataclass(slots=True)
class _TrackMemory:
    person_id: str
    last_box: Box
    last_seen_ms: int
    name: str | None = None
    identity_confidence: float | None = None
    name_confirmed_ms: int = 0
    reid_ema: np.ndarray | None = None
    vote_history: deque[str | None] = field(default_factory=lambda: deque(maxlen=12))


class PersonFaceReIDFusion:
    """Per-robot stateful tracker/fuser binding bodies, faces, gallery names, and ReID."""

    def __init__(self, *, minimum_face_score: float = 0.55, ambiguity_margin: float = 0.08) -> None:
        self.minimum_face_score = minimum_face_score
        self.ambiguity_margin = ambiguity_margin
        self._tracks: dict[str, _TrackMemory] = {}
        self._reid_name_bank: dict[str, tuple[np.ndarray, int]] = {}  # name -> (reid_vec, last_ms)
        self._next_local_id = 1

    def _assign_body_id(self, box: Box, track_id: int | None, now_ms: int) -> str:
        if track_id is not None:
            return f"person_{track_id}"
        # IoU fallback when detector didn't provide a tracker id
        best_id: str | None = None
        best_iou = 0.35
        for pid, mem in self._tracks.items():
            if now_ms - mem.last_seen_ms > 2000:
                continue
            iou = box.iou(mem.last_box)
            if iou > best_iou:
                best_iou = iou
                best_id = pid
        if best_id is not None:
            return best_id
        pid = f"person_{self._next_local_id}"
        self._next_local_id += 1
        return pid

    def _face_body_score(self, face_box: Box, body_box: Box) -> float | None:
        if not face_box.is_valid() or not body_box.is_valid():
            return None
        if face_box.area > body_box.area * 0.65:
            return None
        fcx, fcy = face_box.center
        pad_x = body_box.width * 0.08
        vert = (fcy - body_box.y1) / max(body_box.height, 1e-4)
        if not (body_box.x1 - pad_x <= fcx <= body_box.x2 + pad_x and -0.10 <= vert <= 0.62):
            return None
        containment = face_box.intersection(body_box) / max(face_box.area, 1e-6)
        if containment < 0.55:
            return None
        horiz = 1.0 - min(1.0, abs(fcx - body_box.center[0]) / max(body_box.width * 0.55, 1e-4))
        upper = 1.0 - min(1.0, abs(vert - 0.18) / 0.44)
        return containment * 0.50 + horiz * 0.25 + upper * 0.25

    def update(
        self,
        *,
        people: list[Person3D],
        faces: list[FaceObservation],
        now_ms: int,
        thresholds: IdentityThresholds,
        matcher: Callable[[np.ndarray], tuple[str | None, float, float]] | None = None,
    ) -> list[Person3D]:
        """Match faces to bodies 1-to-1, run gallery voting, and apply ReID/turn-away hold."""
        # 1. Normalize person_ids and ensure track memory exists
        for person in people:
            if person.body_box is not None:
                person.person_id = self._assign_body_id(person.body_box, person.body_track_id, now_ms)
            mem = self._tracks.get(person.person_id)
            if mem is None:
                mem = _TrackMemory(
                    person_id=person.person_id,
                    last_box=person.body_box or Box(0, 0, 1, 1),
                    last_seen_ms=now_ms,
                    vote_history=deque(maxlen=max(1, thresholds.face_vote_window)),
                )
                self._tracks[person.person_id] = mem
            else:
                if person.body_box is not None:
                    mem.last_box = person.body_box
                mem.last_seen_ms = now_ms
            if person.reid_embedding is not None:
                if mem.reid_ema is None or mem.reid_ema.shape != person.reid_embedding.shape:
                    mem.reid_ema = person.reid_embedding.copy()
                else:
                    blended = 0.75 * mem.reid_ema + 0.25 * person.reid_embedding
                    norm = float(np.linalg.norm(blended))
                    mem.reid_ema = blended / max(norm, 1e-8)

        # 2. Ambiguity-rejecting 1-to-1 face -> person association
        candidates: list[tuple[float, int, int]] = []
        per_face_scores: dict[int, list[tuple[float, int]]] = {}
        for fi, face in enumerate(faces):
            scores_for_face: list[tuple[float, int]] = []
            for pi, person in enumerate(people):
                if person.body_box is None:
                    continue
                s = self._face_body_score(face.box, person.body_box)
                if s is not None and s >= self.minimum_face_score:
                    scores_for_face.append((s, pi))
            scores_for_face.sort(reverse=True)
            per_face_scores[fi] = scores_for_face
            if scores_for_face:
                # Reject ambiguous face sitting equally between two overlapping bodies
                if len(scores_for_face) >= 2 and (scores_for_face[0][0] - scores_for_face[1][0]) < self.ambiguity_margin:
                    continue
                candidates.append((scores_for_face[0][0], fi, scores_for_face[0][1]))

        candidates.sort(reverse=True)
        used_faces: set[int] = set()
        used_people: set[int] = set()
        for _score, fi, pi in candidates:
            if fi in used_faces or pi in used_people:
                continue
            used_faces.add(fi)
            used_people.add(pi)
            people[pi].face = faces[fi]

        # 3. Check crowd overlap (bodies heavily overlapping cannot blindly keep unverified track-hold names)
        crowded: set[str] = set()
        for i in range(len(people)):
            bi = people[i].body_box
            if bi is None:
                continue
            for j in range(i + 1, len(people)):
                bj = people[j].body_box
                if bj is None:
                    continue
                if bi.iou(bj) >= thresholds.crowd_iou:
                    crowded.add(people[i].person_id)
                    crowded.add(people[j].person_id)

        # 4. Run face gallery matching + voting + ReID appearance binding
        claimed_names: dict[str, tuple[float, int]] = {}  # name -> (confidence, person_index)
        for idx, person in enumerate(people):
            mem = self._tracks[person.person_id]
            if mem.vote_history.maxlen != max(1, thresholds.face_vote_window):
                mem.vote_history = deque(mem.vote_history, maxlen=max(1, thresholds.face_vote_window))

            matched_now = False
            if person.face is not None and person.face.embedding is not None and matcher is not None:
                name, score, margin = matcher(person.face.embedding)
                accepted = (
                    name is not None
                    and score >= thresholds.face_similarity_threshold
                    and margin >= thresholds.face_min_margin
                )
                mem.vote_history.append(name if accepted else None)
                counts = Counter(v for v in mem.vote_history if v is not None)
                if counts:
                    top_name, top_votes = counts.most_common(1)[0]
                    if top_votes >= thresholds.face_min_votes:
                        person.name = top_name
                        person.identity_state = "identified"
                        person.identity_confidence = round(score if accepted else (mem.identity_confidence or score), 4)
                        person.face.name = top_name
                        person.face.identity_state = "identified"
                        person.face.identity_confidence = person.identity_confidence
                        mem.name = top_name
                        mem.identity_confidence = person.identity_confidence
                        mem.name_confirmed_ms = now_ms
                        if mem.reid_ema is not None:
                            self._reid_name_bank[top_name] = (mem.reid_ema.copy(), now_ms)
                        matched_now = True
                    else:
                        person.identity_state = "pending"
                        person.face.identity_state = "pending"
                else:
                    person.identity_state = "unknown"
                    person.face.identity_state = "unknown"

            # 5. Turn-away / gap identity retention (v2 track-hold upgraded with OSNet ReID!)
            if not matched_now:
                age_ms = now_ms - mem.name_confirmed_ms
                if mem.name is not None:
                    within_short = age_ms <= thresholds.identity_hold_ms
                    within_track = (
                        person.person_id not in crowded
                        and person.face is None  # turned away: body still tracked cleanly
                        and age_ms <= thresholds.identity_track_hold_ms
                    )
                    if within_short or within_track:
                        person.name = mem.name
                        person.identity_state = "identified"
                        person.identity_confidence = mem.identity_confidence
                        matched_now = True

            # 6. Body appearance ReID recovery (re-entry or post-occlusion without frontal face)
            if not matched_now and mem.reid_ema is not None and self._reid_name_bank:
                best_reid_name: str | None = None
                best_reid_sim = -1.0
                second_reid_sim = -1.0
                for cand_name, (cand_vec, saved_ms) in list(self._reid_name_bank.items()):
                    if now_ms - saved_ms > thresholds.reid_hold_ms:
                        continue
                    sim = _cosine(mem.reid_ema, cand_vec)
                    if sim > best_reid_sim:
                        second_reid_sim = best_reid_sim
                        best_reid_sim = sim
                        best_reid_name = cand_name
                    elif sim > second_reid_sim:
                        second_reid_sim = sim
                if (
                    best_reid_name is not None
                    and best_reid_sim >= thresholds.reid_similarity_threshold
                    and (best_reid_sim - max(0.0, second_reid_sim)) >= 0.05
                ):
                    person.name = best_reid_name
                    person.identity_state = "identified"
                    person.identity_confidence = round(best_reid_sim, 4)
                    mem.name = best_reid_name
                    mem.identity_confidence = person.identity_confidence
                    mem.name_confirmed_ms = now_ms

            if person.name and person.identity_state == "identified":
                conf = float(person.identity_confidence or 0.0)
                prev = claimed_names.get(person.name)
                if prev is None:
                    claimed_names[person.name] = (conf, idx)
                elif conf > prev[0]:
                    # Enforce same-frame uniqueness: drop weaker duplicate name
                    loser = people[prev[1]]
                    loser.name = None
                    loser.identity_state = "unknown" if loser.face else "no_face"
                    loser.identity_confidence = None
                    claimed_names[person.name] = (conf, idx)
                else:
                    person.name = None
                    person.identity_state = "unknown" if person.face else "no_face"
                    person.identity_confidence = None

        # 7. Include unmatched faces (e.g., extreme close-up where only head is visible)
        for fi, face in enumerate(faces):
            if fi in used_faces:
                continue
            pid = f"face_{fi + 1}"
            p = Person3D(
                person_id=pid,
                body_track_id=None,
                body_box=None,
                confidence=face.confidence,
                face=face,
                identity_state="unknown",
            )
            people.append(p)

        # Prune stale track memories
        stale = [pid for pid, mem in self._tracks.items() if now_ms - mem.last_seen_ms > 30000]
        for pid in stale:
            del self._tracks[pid]
        return people
