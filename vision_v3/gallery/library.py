"""Upgraded v2 FaceLibrary: incremental feature cache, weight signatures, tombstones, fast cosine search.

Preserves all v2-rebuild gallery invariants:
  1. Incremental `.feature_cache/<model>.npz` keyed by (rel_path, size_bytes, mtime_ns) so
     registering a new person embeds ONLY the new samples rather than the entire gallery.
  2. Automatic invalidation when ``weights_signature`` changes (e.g. buffalo_l -> antelopev2).
  3. Tombstone revocation in ``db.json`` as the commit point for deletion so deleted faces
     stop matching immediately even if file cleanup is deferred.
  4. Atomic temp-file write + os.replace for db, index, and feature cache.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image


def clean_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(value or "").strip()).strip("_")
    if not cleaned:
        raise ValueError("face_id must contain alphanumeric characters")
    return cleaned


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _file_fingerprint(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def _read_bgr_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def _write_bgr_image(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = bgr[:, :, ::-1] if (bgr.ndim == 3 and bgr.shape[2] >= 3) else bgr
    Image.fromarray(np.ascontiguousarray(rgb)).save(path, format="JPEG", quality=92)


class TenantFaceGallery:
    """Thread-safe, multi-tenant isolated face gallery with incremental vector index."""

    def __init__(
        self,
        root: Path,
        *,
        embedding_model: str = "arcface_r100",
        weights_signature: dict[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.embedding_model = embedding_model
        self.weights_signature = weights_signature or {}
        self.samples_root = self.root / "train_faces"
        self.staging_root = self.root / ".staging"
        self.cache_root = self.root / ".feature_cache"
        self.db_path = self.root / "db.json"
        self.index_path = self.root / f"{embedding_model}_index.npz"
        self.index_meta_path = self.root / f"{embedding_model}_index.meta.json"
        self.cache_path = self.cache_root / f"{embedding_model}.npz"
        self.cache_meta_path = self.cache_root / f"{embedding_model}.meta.json"

        self._lock = threading.RLock()
        self._revision = 0
        self._embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._face_ids: list[str] = []
        self._names: list[str] = []
        self._feature_cache: dict[str, tuple[str, np.ndarray]] = {}  # rel_path -> (fp, vec)

        self.root.mkdir(parents=True, exist_ok=True)
        self.samples_root.mkdir(parents=True, exist_ok=True)
        self._load_cache_locked()
        self._load_index_locked()

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def load_db(self) -> dict[str, Any]:
        with self._lock:
            if not self.db_path.exists():
                return {"people": {}}
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            data.setdefault("people", {})
            return data

    def list_people(self) -> list[dict[str, Any]]:
        db = self.load_db()
        out = []
        for face_id, rec in sorted(db["people"].items()):
            if rec.get("revoked"):
                continue
            out.append(
                {
                    "face_id": face_id,
                    "name": rec["name"],
                    "samples": len(rec.get("samples", [])),
                    "updated_at_ms": rec.get("updated_at_ms", 0),
                }
            )
        return out

    def _signature_matches(self, meta_path: Path) -> bool:
        if not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if meta.get("embedding_model") != self.embedding_model:
            return False
        saved_sig = meta.get("weights_signature")
        if self.weights_signature and saved_sig is not None and saved_sig != self.weights_signature:
            return False
        return True

    def _load_cache_locked(self) -> None:
        self._feature_cache.clear()
        if not (self.cache_path.exists() and self._signature_matches(self.cache_meta_path)):
            return
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                keys = data["keys"].tolist()
                fps = data["fingerprints"].tolist()
                vecs = data["embeddings"].astype(np.float32)
            for key, fp, vec in zip(keys, fps, vecs):
                self._feature_cache[str(key)] = (str(fp), vec)
        except Exception:
            self._feature_cache.clear()

    def _save_cache_locked(self) -> None:
        if not self._feature_cache:
            if self.cache_path.exists():
                self.cache_path.unlink(missing_ok=True)
            _atomic_write_json(
                self.cache_meta_path,
                {"embedding_model": self.embedding_model, "weights_signature": self.weights_signature},
            )
            return
        keys = sorted(self._feature_cache.keys())
        fps = [self._feature_cache[k][0] for k in keys]
        vecs = np.stack([self._feature_cache[k][1] for k in keys], axis=0).astype(np.float32)
        _atomic_save_npz(
            self.cache_path,
            keys=np.asarray(keys, dtype="<U256"),
            fingerprints=np.asarray(fps, dtype="<U64"),
            embeddings=vecs,
        )
        _atomic_write_json(
            self.cache_meta_path,
            {"embedding_model": self.embedding_model, "weights_signature": self.weights_signature},
        )

    def _load_index_locked(self) -> None:
        if not (self.index_path.exists() and self._signature_matches(self.index_meta_path)):
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            self._face_ids = []
            self._names = []
            return
        try:
            db = self.load_db()
            active = {fid: rec["name"] for fid, rec in db["people"].items() if not rec.get("revoked")}
            with np.load(self.index_path, allow_pickle=False) as data:
                raw_ids = [str(x) for x in data["face_ids"].tolist()]
                raw_vecs = data["embeddings"].astype(np.float32)
            keep_idx = [i for i, fid in enumerate(raw_ids) if fid in active]
            if keep_idx:
                self._embeddings = raw_vecs[keep_idx]
                self._face_ids = [raw_ids[i] for i in keep_idx]
                self._names = [active[raw_ids[i]] for i in keep_idx]
            else:
                self._embeddings = np.empty((0, 0), dtype=np.float32)
                self._face_ids = []
                self._names = []
        except Exception:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            self._face_ids = []
            self._names = []

    def register_samples(
        self,
        *,
        face_id: str,
        name: str,
        crops_bgr: list[np.ndarray],
        embed_fn: Callable[[np.ndarray], np.ndarray | None],
    ) -> dict[str, Any]:
        """Staged atomic registration that incrementally embeds ONLY the new samples."""
        fid = clean_id(face_id)
        person_name = str(name or "").strip()
        if not person_name:
            raise ValueError("person name must be non-empty")
        if not crops_bgr:
            raise ValueError("at least one face crop is required")

        # 1. Stage crops off the live folder first (prevents partial/corrupt registration polluting gallery)
        stage_dir = self.staging_root / f"{fid}_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_files: list[Path] = []
        staged_vecs: list[np.ndarray] = []
        try:
            for idx, crop in enumerate(crops_bgr):
                vec = embed_fn(crop)
                if vec is None:
                    continue
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-8:
                    continue
                unit = (vec / norm).astype(np.float32)
                img_path = stage_dir / f"sample_{idx:03d}.jpg"
                _write_bgr_image(img_path, crop)
                staged_files.append(img_path)
                staged_vecs.append(unit)
            if not staged_files:
                raise RuntimeError("registration_no_valid_samples")

            # 2. Commit staged files into live gallery + incremental cache under lock
            with self._lock:
                target_dir = self.samples_root / fid
                target_dir.mkdir(parents=True, exist_ok=True)
                rel_paths: list[str] = []
                for src, vec in zip(staged_files, staged_vecs):
                    dst = target_dir / f"{uuid.uuid4().hex[:10]}_{src.name}"
                    os.replace(src, dst)
                    rel = str(dst.relative_to(self.root))
                    rel_paths.append(rel)
                    self._feature_cache[rel] = (_file_fingerprint(dst), vec)

                db = self.load_db()
                existing = db["people"].get(fid, {})
                prev_samples = [] if existing.get("revoked") else list(existing.get("samples", []))
                db["people"][fid] = {
                    "name": person_name,
                    "revoked": False,
                    "samples": prev_samples + rel_paths,
                    "updated_at_ms": int(time.time() * 1000),
                }
                _atomic_write_json(self.db_path, db)
                stats = self._rebuild_index_locked(embed_fn, db)
                self._revision += 1
                return {
                    "face_id": fid,
                    "name": person_name,
                    "added_samples": len(rel_paths),
                    "embedded_new": len(staged_vecs),
                    "reused_cached": stats["reused_cached"],
                    "total_indexed_vectors": stats["total_vectors"],
                    "revision": self._revision,
                }
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def delete_person(
        self,
        face_id: str,
        *,
        embed_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
    ) -> dict[str, Any]:
        """Tombstone revoke in db.json first, filter live vectors immediately, then clean files."""
        fid = clean_id(face_id)
        with self._lock:
            db = self.load_db()
            rec = db["people"].get(fid)
            if rec is None or rec.get("revoked"):
                return {"face_id": fid, "state": "not_found", "removed_vectors": 0}

            # 1. Commit tombstone revocation first so deleted identity can never match again
            samples = list(rec.get("samples", []))
            rec["revoked"] = True
            rec["samples"] = []
            rec["revoked_at_ms"] = int(time.time() * 1000)
            _atomic_write_json(self.db_path, db)

            # 2. Immediately filter in-memory vectors + cache without re-embedding anyone else!
            for rel in samples:
                self._feature_cache.pop(rel, None)
            before = len(self._face_ids)
            keep = [i for i, existing_fid in enumerate(self._face_ids) if existing_fid != fid]
            if keep:
                self._embeddings = self._embeddings[keep]
                self._face_ids = [self._face_ids[i] for i in keep]
                self._names = [self._names[i] for i in keep]
            else:
                self._embeddings = np.empty((0, 0), dtype=np.float32)
                self._face_ids = []
                self._names = []
            self._persist_index_locked()
            self._save_cache_locked()
            self._revision += 1

            # 3. Clean up disk samples (report cleanup_pending if OS holds file lock)
            cleanup_pending = False
            person_dir = self.samples_root / fid
            if person_dir.exists():
                try:
                    shutil.rmtree(person_dir)
                except OSError:
                    cleanup_pending = True

            return {
                "face_id": fid,
                "state": "deleted",
                "removed_vectors": before - len(self._face_ids),
                "cleanup_pending": cleanup_pending,
                "revision": self._revision,
            }

    def ensure_index(self, embed_fn: Callable[[np.ndarray], np.ndarray | None]) -> dict[str, Any]:
        """Rebuild index incrementally on startup (re-embeds all if weights_signature changed)."""
        with self._lock:
            db = self.load_db()
            if not self._signature_matches(self.cache_meta_path):
                self._feature_cache.clear()
            stats = self._rebuild_index_locked(embed_fn, db)
            self._revision += 1
            return stats

    def _rebuild_index_locked(
        self,
        embed_fn: Callable[[np.ndarray], np.ndarray | None],
        db: dict[str, Any],
    ) -> dict[str, int]:
        reused = 0
        embedded = 0
        valid_keys: set[str] = set()
        new_fids: list[str] = []
        new_names: list[str] = []
        new_vecs: list[np.ndarray] = []

        for fid, rec in sorted(db["people"].items()):
            if rec.get("revoked"):
                continue
            pname = str(rec["name"])
            for rel in rec.get("samples", []):
                path = self.root / rel
                if not path.is_file():
                    continue
                valid_keys.add(rel)
                fp = _file_fingerprint(path)
                cached = self._feature_cache.get(rel)
                if cached is not None and cached[0] == fp:
                    vec = cached[1]
                    reused += 1
                else:
                    raw = embed_fn(_read_bgr_image(path))
                    if raw is None:
                        continue
                    norm = float(np.linalg.norm(raw))
                    if norm <= 1e-8:
                        continue
                    vec = (raw / norm).astype(np.float32)
                    self._feature_cache[rel] = (fp, vec)
                    embedded += 1
                new_fids.append(fid)
                new_names.append(pname)
                new_vecs.append(vec)

        # Prune deleted sample entries from cache
        for stale in [k for k in self._feature_cache if k not in valid_keys]:
            del self._feature_cache[stale]

        if new_vecs:
            self._embeddings = np.stack(new_vecs, axis=0).astype(np.float32)
        else:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
        self._face_ids = new_fids
        self._names = new_names
        self._persist_index_locked()
        self._save_cache_locked()
        return {"reused_cached": reused, "embedded": embedded, "total_vectors": len(new_vecs)}

    def _persist_index_locked(self) -> None:
        if len(self._face_ids) > 0:
            _atomic_save_npz(
                self.index_path,
                face_ids=np.asarray(self._face_ids, dtype="<U128"),
                embeddings=self._embeddings,
            )
        elif self.index_path.exists():
            self.index_path.unlink(missing_ok=True)
        _atomic_write_json(
            self.index_meta_path,
            {"embedding_model": self.embedding_model, "weights_signature": self.weights_signature},
        )

    def match(self, embedding: np.ndarray, *, top_samples: int = 3) -> tuple[str | None, float, float]:
        """Vectorized cosine search returning (best_name, best_score, margin_over_second)."""
        with self._lock:
            if self._embeddings.size == 0 or embedding.size == 0:
                return None, 0.0, 0.0
            if self._embeddings.shape[1] != embedding.shape[0]:
                return None, 0.0, 0.0
            norm = float(np.linalg.norm(embedding))
            if norm <= 1e-8:
                return None, 0.0, 0.0
            q = (embedding / norm).astype(np.float32)
            sims = self._embeddings @ q  # (N,)
            by_name: dict[str, list[float]] = {}
            for name, sim in zip(self._names, sims.tolist()):
                by_name.setdefault(name, []).append(float(sim))
            ranked: list[tuple[float, str]] = []
            for name, scores in by_name.items():
                scores.sort(reverse=True)
                k = max(1, min(top_samples, len(scores)))
                ranked.append((sum(scores[:k]) / k, name))
            ranked.sort(reverse=True)
            best_score, best_name = ranked[0]
            second_score = ranked[1][0] if len(ranked) >= 2 else 0.0
            return best_name, round(best_score, 4), round(best_score - second_score, 4)
