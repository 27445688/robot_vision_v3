"""Multi-tenant face gallery manager isolating identities across cloud robot tenants."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vision_v3.config import GalleryConfig
from vision_v3.gallery.library import TenantFaceGallery, clean_id
from vision_v3.gallery.operation_store import FaceOperationStore


class MultiTenantGalleryManager:
    """Routes gallery matching and registration/deletion to per-tenant isolated galleries."""

    def __init__(
        self,
        config: GalleryConfig,
        *,
        embed_fn: Callable[[np.ndarray], np.ndarray | None],
        weights_signature: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self._embed_fn = embed_fn
        self._weights_signature = weights_signature or {}
        self._lock = threading.RLock()
        self._galleries: dict[str, TenantFaceGallery] = {}
        self._stores: dict[str, FaceOperationStore] = {}

    def gallery_for(self, tenant_id: str | None = None) -> TenantFaceGallery:
        tid = clean_id(tenant_id or self.config.default_tenant)
        with self._lock:
            gallery = self._galleries.get(tid)
            if gallery is None:
                gallery = TenantFaceGallery(
                    Path(self.config.root) / tid,
                    embedding_model=self.config.embedding_model,
                    weights_signature=self._weights_signature,
                )
                gallery.ensure_index(self._embed_fn)
                self._galleries[tid] = gallery
            return gallery

    def store_for(self, tenant_id: str | None = None) -> FaceOperationStore:
        tid = clean_id(tenant_id or self.config.default_tenant)
        with self._lock:
            store = self._stores.get(tid)
            if store is None:
                store = FaceOperationStore(Path(self.config.state_root) / tid / "face_operations.sqlite3")
                self._stores[tid] = store
            return store

    def match(self, tenant_id: str, embedding: np.ndarray) -> tuple[str | None, float, float]:
        return self.gallery_for(tenant_id).match(embedding)

    def register(
        self,
        *,
        tenant_id: str,
        face_id: str,
        name: str,
        crops_bgr: list[np.ndarray],
    ) -> dict[str, Any]:
        store = self.store_for(tenant_id)
        fid = clean_id(face_id)
        store.save(
            fid,
            {
                "face_id": fid,
                "name": name,
                "action": "register",
                "state": "indexing",
                "updated_at_ms": int(time.time() * 1000),
            },
        )
        try:
            result = self.gallery_for(tenant_id).register_samples(
                face_id=fid,
                name=name,
                crops_bgr=crops_bgr,
                embed_fn=self._embed_fn,
            )
            record = {
                **result,
                "action": "register",
                "state": "completed",
                "updated_at_ms": int(time.time() * 1000),
            }
            store.save(fid, record)
            return record
        except Exception as exc:
            record = {
                "face_id": fid,
                "name": name,
                "action": "register",
                "state": "failed",
                "error": str(exc),
                "updated_at_ms": int(time.time() * 1000),
            }
            store.save(fid, record)
            raise

    def delete(self, *, tenant_id: str, face_id: str) -> dict[str, Any]:
        store = self.store_for(tenant_id)
        fid = clean_id(face_id)
        result = self.gallery_for(tenant_id).delete_person(fid, embed_fn=self._embed_fn)
        record = {
            **result,
            "action": "delete",
            "updated_at_ms": int(time.time() * 1000),
        }
        store.save(fid, record)
        return record

    def close(self) -> None:
        with self._lock:
            for store in self._stores.values():
                store.close()
            self._stores.clear()
