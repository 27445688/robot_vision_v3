"""Ported from v2: SQLite WAL store for durable face management operation state."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class FaceOperationStore:
    """Durable per-tenant operation record store; marks unfinished ops failed on restart."""

    def __init__(self, path: Path | None = None) -> None:
        self._lock = threading.Lock()
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(path) if path is not None else ":memory:",
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS face_records (face_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self._conn.commit()
        self._mark_interrupted_on_startup()

    def _mark_interrupted_on_startup(self) -> None:
        records = self.load_all()
        for face_id, rec in records.items():
            if rec.get("state") in {"queued", "sampling", "indexing", "deleting"}:
                rec["state"] = "failed"
                rec["reason"] = "runtime_restarted"
                self.save(face_id, rec)

    def load_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            if self._conn is None:
                return {}
            return {
                face_id: json.loads(payload)
                for face_id, payload in self._conn.execute("SELECT face_id, payload FROM face_records")
            }

    def get(self, face_id: str) -> dict[str, Any] | None:
        with self._lock:
            if self._conn is None:
                return None
            row = self._conn.execute(
                "SELECT payload FROM face_records WHERE face_id=?",
                (face_id,),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def save(self, face_id: str, record: dict[str, Any] | None) -> None:
        with self._lock:
            if self._conn is None:
                return
            with self._conn:
                if record is None:
                    self._conn.execute("DELETE FROM face_records WHERE face_id=?", (face_id,))
                else:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO face_records VALUES (?, ?)",
                        (face_id, json.dumps(record, ensure_ascii=False)),
                    )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
