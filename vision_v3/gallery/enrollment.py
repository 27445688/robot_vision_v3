"""Getting to know somebody's face while they look into the camera."""

from __future__ import annotations

import asyncio

import numpy as np

from vision_v3.core.types import Person3D
from vision_v3.gallery.library import unit

TIME_LIMIT_S = 10.0
WANTED_VIEWS = 10
ENOUGH_VIEWS = 5  # when the time is up
VIEW_INTERVAL_MS = 200  # so the views cover two seconds of small movements and not one instant
MIN_FACE_PX = 60
MAX_YAW_DEG = 30.0
MAX_PITCH_DEG = 25.0


def _is_good_view(person: Person3D) -> bool:
    face, pose = person.face, person.head_pose
    if face is None or face.embedding is None or not face.liveness_ok:
        return False
    if min(face.box.width, face.box.height) < MIN_FACE_PX:
        return False
    if pose is None:  # with landmarks that were too weak for a pose, the face is not clearly visible
        return person.keypoints is None
    return abs(pose.yaw_deg) <= MAX_YAW_DEG and abs(pose.pitch_deg) <= MAX_PITCH_DEG


class Enrollment:
    """Collects views of one person's face, frame by frame, until there are enough."""

    def __init__(self, person_id: str) -> None:
        self.person_id = person_id
        self.views: list[np.ndarray] = []
        self.complete = asyncio.Event()
        self._last_ms: int | None = None

    def average(self) -> np.ndarray:
        return unit(np.mean(self.views, axis=0))

    def look(self, people: list[Person3D], now_ms: int, *, same_face: float) -> None:
        """Take this frame's view if it is a good one. ``same_face``: from which similarity on it is them."""
        if self._last_ms is not None and 0 <= now_ms - self._last_ms < VIEW_INTERVAL_MS:
            return
        person = next((p for p in people if p.person_id == self.person_id), None)
        if person is None or not _is_good_view(person):
            return
        view = unit(person.face.embedding)
        if self.views and float(self.average() @ view) < same_face:
            return  # somebody else's face, for example of a person leaning in
        self.views.append(view)
        self._last_ms = now_ms
        if len(self.views) >= WANTED_VIEWS:
            self.complete.set()
