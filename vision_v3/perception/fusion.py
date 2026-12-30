"""Upgraded v2 Person-Face Fusion + OSNet Body ReID + Multi-Frame Identity Voting.

Reuses v2's proven ambiguity-rejecting 1-to-1 face-to-body scoring and turn-away
identity hold, and upgrades it with:
  1. Multi-frame identity vote window per track (prevents single-frame false IDs)
  2. Body appearance ReID embedding memory (re-identifies people after turning away,
     crowd occlusion, or briefly leaving and re-entering the camera view)
  3. Strict same-frame uniqueness (never assigns the same name to two people in one frame)

Evidence order: a clearly visible face outranks body appearance and turn-away hold. Similar clothes
can recover a name while the face cannot be judged, but never contradict a face that has been.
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
    seen_frames: int = 1
    velocity_xy_per_s: tuple[float, float] = (0.0, 0.0)
    name: str | None = None
    identity_confidence: float | None = None
    name_confirmed_ms: int = 0
    reid_ema: np.ndarray | None = None
    last_liveness_ok: bool = True
    last_liveness_depth_std_m: float | None = None
    vote_history: deque[str | None] = field(default_factory=lambda: deque(maxlen=12))
    name_from_face: bool = False  # False when ``name`` was only recovered from body appearance
    face_judged: bool = False  # a clear face has been seen on this track
    face_resembles: str | None = None  # who that face looks like, None = nobody in the gallery
    face_conflicts: int = 0  # consecutive clear faces that contradict ``name``

    def predicted_box(self, now_ms: int) -> Box:
        dt_ms = now_ms - self.last_seen_ms
        if dt_ms <= 0 or dt_ms > 500:
            return self.last_box
        dt_s = dt_ms / 1000.0
        vx, vy = self.velocity_xy_per_s
        dx = max(-self.last_box.width * 0.6, min(self.last_box.width * 0.6, vx * dt_s))
        dy = max(-self.last_box.height * 0.6, min(self.last_box.height * 0.6, vy * dt_s))
        return Box(
            self.last_box.x1 + dx,
            self.last_box.y1 + dy,
            self.last_box.x2 + dx,
            self.last_box.y2 + dy,
        )


def _face_box_from_keypoints(person: Person3D) -> Box | None:
    """Estimate a tight face box from RTMW 68-pt facial landmarks on FaceReID-skipped frames."""
    if person.keypoints is None:
        return None
    f68 = person.keypoints.face68
    valid = f68[f68[:, 2] >= 0.30]
    if valid.shape[0] < 6:
        return None
    x1 = float(valid[:, 0].min())
    y1 = float(valid[:, 1].min())
    x2 = float(valid[:, 0].max())
    y2 = float(valid[:, 1].max())
    w = x2 - x1
    h = y2 - y1
    if w < 4.0 or h < 4.0:
        return None
    box = Box(x1 - w * 0.12, y1 - h * 0.22, x2 + w * 0.12, y2 + h * 0.08)
    return box if box.is_valid() else None


class PersonFaceReIDFusion:
    """Per-robot stateful tracker/fuser binding bodies, faces, gallery names, and ReID."""

    def __init__(
        self,
        *,
        minimum_face_score: float = 0.55,
        ambiguity_margin: float = 0.08,
        clear_face_min_px: float = 40.0,
        clear_face_max_yaw_deg: float = 45.0,
    ) -> None:
        self.minimum_face_score = minimum_face_score
        self.ambiguity_margin = ambiguity_margin
        self.clear_face_min_px = clear_face_min_px
        self.clear_face_max_yaw_deg = clear_face_max_yaw_deg
        self._tracks: dict[str, _TrackMemory] = {}
        self._reid_name_bank: dict[str, tuple[np.ndarray, int]] = {}  # name -> (reid_vec, last_ms)
        self._next_local_id = 1

    def has_face_conflict(self, person_id: str) -> bool:
        """True when a named track recently saw a contradicting clear face (wakes FaceReID)."""
        mem = self._tracks.get(person_id)
        return mem is not None and mem.face_conflicts > 0

    def name_person(self, person_id: str, name: str, now_ms: int, thresholds: IdentityThresholds) -> None:
        """Their face has just been remembered: they are ``name`` from the next frame on."""
        mem = self._tracks.get(person_id)
        if mem is None:
            return
        mem.vote_history.extend([name] * thresholds.face_min_votes)
        mem.name, mem.identity_confidence, mem.name_confirmed_ms = name, 1.0, now_ms
        mem.name_from_face = mem.face_judged = True
        mem.face_resembles, mem.face_conflicts = name, 0

    def _drop_forgotten(self, is_known: Callable[[str], bool]) -> None:
        """A forgotten name is gone at once, also for somebody who is turned away right now."""
        for mem in self._tracks.values():
            if any(name is not None and not is_known(name) for name in (mem.name, *mem.vote_history)):
                mem.vote_history.clear()
                mem.name = mem.identity_confidence = mem.face_resembles = None
                mem.name_from_face = False
                mem.face_conflicts = 0
        for name in [name for name in self._reid_name_bank if not is_known(name)]:
            del self._reid_name_bank[name]

    def _assign_body_ids(self, people: list[Person3D], now_ms: int) -> None:
        """Assign unique per-frame person IDs via explicit tracker IDs or 2-stage velocity-predicted IoU."""
        used_pids: set[str] = set()
        unassigned: list[int] = []
        for idx, person in enumerate(people):
            if person.body_box is None:
                continue
            if person.body_track_id is not None:
                pid = f"person_{person.body_track_id}"
                person.person_id = pid
                used_pids.add(pid)
            else:
                unassigned.append(idx)

        if unassigned:
            # Stage 1: 1-to-1 greedy IoU against velocity-predicted track boxes
            pairs: list[tuple[float, int, str]] = []
            for idx in unassigned:
                box = people[idx].body_box
                if box is None:
                    continue
                for pid, mem in self._tracks.items():
                    if pid in used_pids:
                        continue
                    age_ms = now_ms - mem.last_seen_ms
                    if age_ms > 4000:
                        continue
                    pred = mem.predicted_box(now_ms)
                    iou = max(box.iou(pred), box.iou(mem.last_box))
                    min_iou = 0.25 if age_ms <= 2000 else 0.40
                    if iou > min_iou:
                        pairs.append((iou, idx, pid))
            pairs.sort(key=lambda item: item[0], reverse=True)
            matched_idxs: set[int] = set()
            for _iou, idx, pid in pairs:
                if idx in matched_idxs or pid in used_pids:
                    continue
                people[idx].person_id = pid
                matched_idxs.add(idx)
                used_pids.add(pid)

            # Stage 2: short-gap center-distance + size-consistency recovery (handles fast desktop motion)
            rem_unassigned = [idx for idx in unassigned if idx not in matched_idxs]
            if rem_unassigned:
                dist_pairs: list[tuple[float, int, str]] = []
                for idx in rem_unassigned:
                    box = people[idx].body_box
                    if box is None or not box.is_valid():
                        continue
                    bcx, bcy = box.center
                    for pid, mem in self._tracks.items():
                        if pid in used_pids or (now_ms - mem.last_seen_ms) > 1500:
                            continue
                        pred = mem.predicted_box(now_ms)
                        if not pred.is_valid():
                            continue
                        area_ratio = box.area / max(pred.area, 1.0)
                        if not (0.50 <= area_ratio <= 2.0):
                            continue
                        pcx, pcy = pred.center
                        diag = max(32.0, float(np.hypot(pred.width, pred.height)))
                        norm_dist = float(np.hypot(bcx - pcx, bcy - pcy)) / diag
                        if norm_dist <= 0.55:
                            dist_pairs.append((norm_dist, idx, pid))
                dist_pairs.sort(key=lambda item: item[0])
                for _nd, idx, pid in dist_pairs:
                    if idx in matched_idxs or pid in used_pids:
                        continue
                    people[idx].person_id = pid
                    matched_idxs.add(idx)
                    used_pids.add(pid)

            for idx in unassigned:
                if idx in matched_idxs:
                    continue
                while True:
                    pid = f"person_{self._next_local_id}"
                    self._next_local_id += 1
                    if pid not in used_pids and pid not in self._tracks:
                        break
                people[idx].person_id = pid
                used_pids.add(pid)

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

    def _is_clear_face(self, person: Person3D) -> bool:
        """Whether a low gallery score means 'someone else' rather than 'too small or side-on to tell'."""
        if person.face is None or min(person.face.box.width, person.face.box.height) < self.clear_face_min_px:
            return False
        if person.head_pose is None:
            # Landmarks were available but too weak for a head pose: the face is not clearly visible
            return person.keypoints is None
        return abs(person.head_pose.yaw_deg) <= self.clear_face_max_yaw_deg

    @staticmethod
    def _judge_face(mem: _TrackMemory, resembles: str | None, thresholds: IdentityThresholds) -> None:
        """Record who a clear face looks like and revoke a track name it contradicts.

        A name confirmed by face votes takes as many contradicting faces to revoke as it took votes
        to confirm, so one blurred frame changes nothing. A name borrowed from body appearance goes
        at the first contradiction.
        """
        mem.face_judged = True
        mem.face_resembles = resembles
        if mem.name is None or resembles == mem.name:
            mem.face_conflicts = 0
            return
        mem.face_conflicts += 1
        if mem.face_conflicts >= (thresholds.face_min_votes if mem.name_from_face else 1):
            mem.vote_history = deque(
                (v for v in mem.vote_history if v != mem.name), maxlen=mem.vote_history.maxlen
            )
            mem.name = None
            mem.identity_confidence = None
            mem.name_from_face = False
            mem.face_conflicts = 0

    def update(
        self,
        *,
        people: list[Person3D],
        faces: list[FaceObservation],
        now_ms: int,
        thresholds: IdentityThresholds,
        matcher: Callable[[np.ndarray], tuple[str | None, float, float]] | None = None,
        is_known: Callable[[str], bool] | None = None,
        face_reid_skipped: bool = False,
        head_moving: bool = False,
    ) -> list[Person3D]:
        """Match faces to bodies 1-to-1, run gallery voting, and apply ReID/turn-away hold."""
        if is_known is not None:
            self._drop_forgotten(is_known)
        # 1. Normalize person_ids 1-to-1 (preventing multi-person ID collisions) and update memory
        self._assign_body_ids(people, now_ms)
        for person in people:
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
                    dt_ms = now_ms - mem.last_seen_ms
                    if head_moving:
                        mem.velocity_xy_per_s = (0.0, 0.0)
                    elif 10 <= dt_ms <= 600:
                        old_cx, old_cy = mem.last_box.center
                        new_cx, new_cy = person.body_box.center
                        dt_s = dt_ms / 1000.0
                        inst_vx = (new_cx - old_cx) / dt_s
                        inst_vy = (new_cy - old_cy) / dt_s
                        ovx, ovy = mem.velocity_xy_per_s
                        mem.velocity_xy_per_s = (0.6 * ovx + 0.4 * inst_vx, 0.6 * ovy + 0.4 * inst_vy)
                    elif dt_ms > 600:
                        mem.velocity_xy_per_s = (0.0, 0.0)
                    mem.last_box = person.body_box
                mem.last_seen_ms = now_ms
                mem.seen_frames += 1
            vx, vy = mem.velocity_xy_per_s
            person.velocity_px_per_s = (round(vx, 1), round(vy, 1))
            if head_moving:  # then everybody moves in the picture, and nobody can tell who really does
                person.motion_state = "unknown"
            elif (
                mem.seen_frames >= 2
                and person.body_box is not None
                and person.body_box.is_valid()
                and abs(vx) >= max(45.0, person.body_box.width * 0.85)
            ):
                person.motion_state = "moving_left" if vx < 0.0 else "moving_right"
            else:
                person.motion_state = "stationary"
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
            mem = self._tracks.get(people[pi].person_id)
            if mem is not None:
                mem.last_liveness_ok = faces[fi].liveness_ok
                mem.last_liveness_depth_std_m = faces[fi].liveness_depth_std_m
        for person in people:
            # Landmarks come with every frame, face detection only now and then. Whoever follows the
            # face needs it on every frame, and without jumps between two ways of measuring it.
            person.face_box = _face_box_from_keypoints(person) or (person.face.box if person.face else None)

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
        claimed_names: dict[str, tuple[tuple[bool, float], int]] = {}  # name -> (rank, person_index)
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
                if accepted:
                    self._judge_face(mem, name, thresholds)
                elif self._is_clear_face(person):
                    self._judge_face(mem, name if score >= thresholds.face_reject_similarity else None, thresholds)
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
                        mem.name_from_face = True
                        mem.identity_confidence = person.identity_confidence
                        mem.name_confirmed_ms = now_ms
                        # Only learn an appearance while the face in this very frame confirms the name
                        if mem.reid_ema is not None and accepted and name == top_name:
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
                    and (not mem.face_judged or mem.face_resembles == best_reid_name)
                ):
                    mem.name_from_face = mem.name_from_face and mem.name == best_reid_name
                    person.name = best_reid_name
                    person.identity_state = "identified"
                    person.identity_confidence = round(best_reid_sim, 4)
                    mem.name = best_reid_name
                    mem.identity_confidence = person.identity_confidence
                    mem.name_confirmed_ms = now_ms

            if person.name and person.identity_state == "identified":
                # Face and body similarities are on different scales, so compare the kind of evidence first
                rank = (mem.name_from_face, float(person.identity_confidence or 0.0))
                prev = claimed_names.get(person.name)
                if prev is None:
                    claimed_names[person.name] = (rank, idx)
                elif rank > prev[0]:
                    # Enforce same-frame uniqueness: drop weaker duplicate name
                    loser = people[prev[1]]
                    loser.name = None
                    loser.identity_state = "unknown" if loser.face else "no_face"
                    loser.identity_confidence = None
                    claimed_names[person.name] = (rank, idx)
                else:
                    person.name = None
                    person.identity_state = "unknown" if person.face else "no_face"
                    person.identity_confidence = None

        # 6b. On FaceReID-skipped frames, the landmarks still tell whether there is a face
        if face_reid_skipped:
            for person in people:
                mem = self._tracks.get(person.person_id)
                if person.face_box is None or mem is None:
                    continue
                if person.identity_state == "identified":
                    person.face = FaceObservation(
                        box=person.face_box,
                        confidence=person.confidence,
                        embedding=None,
                        landmarks5=None,
                        name=person.name,
                        identity_state=person.identity_state,
                        identity_confidence=person.identity_confidence,
                        liveness_depth_std_m=mem.last_liveness_depth_std_m,
                        liveness_ok=mem.last_liveness_ok,
                    )
                else:
                    person.identity_state = "unknown"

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
                face_box=face.box,
                identity_state="unknown",
            )
            people.append(p)

        # Prune stale track memories
        stale = [pid for pid, mem in self._tracks.items() if now_ms - mem.last_seen_ms > 30000]
        for pid in stale:
            del self._tracks[pid]
        return people
