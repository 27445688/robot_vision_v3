"""The faces V3 remembers: a name and some face vectors per person, never a picture.

All robots of one tenant know the same people, other tenants do not. One name stands for one person:
it is what the robot calls them, and what they are forgotten by.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

COMPARED_VIEWS = 3  # somebody is compared by their most similar views, so one odd view decides nothing
_NAME = re.compile(r"[\w·\- ]{1,40}")
_TABLE = """CREATE TABLE IF NOT EXISTS faces (
    tenant TEXT NOT NULL,
    name TEXT NOT NULL,
    model TEXT NOT NULL,
    views INTEGER NOT NULL,
    vectors BLOB NOT NULL,
    remembered_at_ms INTEGER NOT NULL,
    PRIMARY KEY (tenant, name)
)"""


def clean_name(name: str | None) -> str | None:
    """``name`` the way it is stored, or None if nobody can be called that."""
    name = (name or "").strip()
    return name if _NAME.fullmatch(name) else None


def unit(vector: np.ndarray) -> np.ndarray:
    return (vector / max(float(np.linalg.norm(vector)), 1e-8)).astype(np.float32)


@dataclass(frozen=True, slots=True)
class _Face:
    vectors: np.ndarray  # one view per row, each of length 1
    remembered_at_ms: int


class FaceLibrary:
    def __init__(
        self, path: str | Path, *, model: str, embed: Callable[[np.ndarray], np.ndarray | None]
    ) -> None:
        """``model`` names the network behind the vectors: those of another one cannot be compared."""
        self._path = Path(path)
        self._model = model
        self._embed = embed
        self._changing = threading.Lock()
        # Replaced as a whole on every change, so looking faces up needs no lock
        self._tenants: dict[str, dict[str, _Face]] = {}
        self._times_forgotten: dict[str, int] = {}
        if self._path.exists():
            self._load()

    def people(self, tenant: str) -> list[dict[str, Any]]:
        return [
            {"name": name, "views": len(face.vectors), "remembered_at_ms": face.remembered_at_ms}
            for name, face in sorted(self._tenants.get(tenant, {}).items())
        ]

    def knows(self, tenant: str, name: str) -> bool:
        return name in self._tenants.get(tenant, {})

    def match(self, tenant: str, vector: np.ndarray) -> tuple[str | None, float, float]:
        """Who ``vector`` resembles most, how much, and by how much more than the next person."""
        vector = unit(vector)
        scores = sorted(
            (
                (float(np.sort(face.vectors @ vector)[-COMPARED_VIEWS:].mean()), name)
                for name, face in self._tenants.get(tenant, {}).items()
                if face.vectors.shape[1:] == vector.shape
            ),
            reverse=True,
        )
        if not scores:
            return None, 0.0, 0.0
        best, name = scores[0]
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        return name, round(best, 4), round(best - runner_up, 4)

    def remember(self, tenant: str, name: str, vectors: Iterable[np.ndarray]) -> dict[str, Any]:
        """Remember somebody by some views of their face; replaces whoever had this name."""
        stored = clean_name(name)
        views = [unit(vector) for vector in vectors]
        if stored is None or not views:
            raise ValueError("a name and at least one view of the face are needed")
        face = _Face(np.stack(views), time.time_ns() // 1_000_000)
        with self._changing:
            with self._database() as db:
                db.execute(
                    "INSERT OR REPLACE INTO faces VALUES (?, ?, ?, ?, ?, ?)",
                    (tenant, stored, self._model, len(views), face.vectors.tobytes(), face.remembered_at_ms),
                )
            self._tenants = {**self._tenants, tenant: {**self._tenants.get(tenant, {}), stored: face}}
        return {"name": stored, "views": len(views)}

    def remember_photos(self, tenant: str, name: str, photos_bgr: Iterable[np.ndarray]) -> dict[str, Any]:
        """The same from photos that show nobody but this person."""
        vectors = [self._embed(photo) for photo in photos_bgr]
        if any(vector is None for vector in vectors):
            raise ValueError("there is no face to be seen in one of the photos")
        return self.remember(tenant, name, vectors)

    def forget(self, tenant: str, name: str) -> bool:
        """False if nobody is called that."""
        with self._changing:
            with self._database() as db:
                gone = db.execute("DELETE FROM faces WHERE tenant = ? AND name = ?", (tenant, name)).rowcount
            others = {known: face for known, face in self._tenants.get(tenant, {}).items() if known != name}
            self._tenants = {**self._tenants, tenant: others}
            self._times_forgotten[tenant] = self.times_forgotten(tenant) + 1
        return gone > 0

    def times_forgotten(self, tenant: str) -> int:
        """Changes when somebody is forgotten, for whoever keeps texts for a while that may name them."""
        return self._times_forgotten.get(tenant, 0)

    def _load(self) -> None:
        with self._database() as db:
            rows = db.execute("SELECT tenant, name, model, views, vectors, remembered_at_ms FROM faces").fetchall()
        other_model = 0
        for tenant, name, model, views, vectors, remembered_at_ms in rows:
            if model != self._model:
                other_model += 1
                continue
            stored = np.frombuffer(vectors, np.float32).reshape(views, -1)
            self._tenants.setdefault(tenant, {})[name] = _Face(stored, remembered_at_ms)
        if other_model:
            logger.warning(
                "%d faces were remembered with another recognition model than %s and have to be remembered again",
                other_model,
                self._model,
            )

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("PRAGMA secure_delete = ON")  # overwrite forgotten faces instead of only unlinking them
            db.execute(_TABLE)
            yield db
