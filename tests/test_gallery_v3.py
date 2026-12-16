"""Tests for multi-tenant incremental face gallery, weight-signature invalidation, and WAL recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision_v3.config import GalleryConfig
from vision_v3.gallery.library import TenantFaceGallery
from vision_v3.gallery.manager import MultiTenantGalleryManager
from vision_v3.gallery.operation_store import FaceOperationStore
from vision_v3.inference.backends import FakeFaceReIDBackend


def _crop(color_bgr: tuple[int, int, int]) -> np.ndarray:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    return img


def test_incremental_cache_weight_signature_and_tombstone_delete(tmp_path: Path) -> None:
    backend = FakeFaceReIDBackend(dim=64)
    embed_calls = 0

    def counting_embed(crop: np.ndarray) -> np.ndarray | None:
        nonlocal embed_calls
        embed_calls += 1
        return backend.embed_crop(crop)

    gal_root = tmp_path / "tenant_x"
    g1 = TenantFaceGallery(gal_root, embedding_model="arcface_r100", weights_signature={"ver": "v1"})
    r1 = g1.register_samples(face_id="u_alice", name="Alice", crops_bgr=[_crop((20, 40, 220))] * 3, embed_fn=counting_embed)
    assert r1["added_samples"] == 3
    assert embed_calls == 3

    # Register Bob: Alice's 3 samples MUST be reused from incremental feature cache!
    r2 = g1.register_samples(face_id="u_bob", name="Bob", crops_bgr=[_crop((220, 180, 20))] * 2, embed_fn=counting_embed)
    assert r2["reused_cached"] == 5  # 3 Alice + 2 newly staged Bob cached before index rebuild
    assert embed_calls == 5  # ONLY Bob's 2 new crops were embedded, never re-embedding Alice!

    # Matching works accurately
    alice_vec = backend.embed_crop(_crop((20, 40, 220)))
    assert alice_vec is not None
    name, score, margin = g1.match(alice_vec)
    assert name == "Alice" and score > 0.99 and margin > 0.2

    # Tombstone deletion immediately prevents Alice from matching
    del_res = g1.delete_person("u_alice")
    assert del_res["state"] == "deleted" and del_res["removed_vectors"] == 3
    name_after, _, _ = g1.match(alice_vec)
    assert name_after != "Alice"

    # Changing weights_signature forces full cache invalidation & re-embed on restart
    embed_calls_v2 = 0

    def counting_embed_v2(crop: np.ndarray) -> np.ndarray | None:
        nonlocal embed_calls_v2
        embed_calls_v2 += 1
        return backend.embed_crop(crop)

    g2 = TenantFaceGallery(gal_root, embedding_model="arcface_r100", weights_signature={"ver": "v2_antelope"})
    stats = g2.ensure_index(counting_embed_v2)
    assert stats["reused_cached"] == 0
    assert stats["embedded"] == 2  # Bob's 2 surviving samples re-embedded for new weights
    assert embed_calls_v2 == 2


def test_multi_tenant_isolation_and_wal_restart_recovery(tmp_path: Path) -> None:
    backend = FakeFaceReIDBackend(dim=64)
    cfg = GalleryConfig(root=str(tmp_path / "galleries"), state_root=str(tmp_path / "state"))
    mgr = MultiTenantGalleryManager(cfg, embed_fn=backend.embed_crop, weights_signature=backend.weights_signature())
    try:
        mgr.register(tenant_id="home_a", face_id="f1", name="爸爸", crops_bgr=[_crop((10, 200, 30))] * 2)
        vec = backend.embed_crop(_crop((10, 200, 30)))
        assert vec is not None
        assert mgr.match("home_a", vec)[0] == "爸爸"
        # Tenant B must NEVER see Tenant A's faces
        assert mgr.match("home_b", vec)[0] is None
    finally:
        mgr.close()

    # Verify interrupted operations in SQLite WAL are marked failed/runtime_restarted on reboot
    db_path = tmp_path / "wal_test.sqlite3"
    s1 = FaceOperationStore(db_path)
    s1.save("f_pending", {"face_id": "f_pending", "state": "indexing"})
    s1.close()

    s2 = FaceOperationStore(db_path)
    rec = s2.get("f_pending")
    s2.close()
    assert rec is not None and rec["state"] == "failed" and rec["reason"] == "runtime_restarted"
