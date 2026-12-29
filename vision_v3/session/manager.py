"""Multi-robot SessionManager orchestrating concurrent RobotSessions over shared GPU pools."""

from __future__ import annotations

import threading
import time
from typing import Any

from vision_v3.compat.v2_adapter import LegacyV2CompatAdapter
from vision_v3.config import (
    LiveCalibrationStore,
    RobotRegistryConfig,
    ServerConfig,
)
from vision_v3.core.clock import ClockRecorder
from vision_v3.gallery import FaceLibrary
from vision_v3.inference.pool import SharedGpuInferencePool
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.session.robot_session import RobotSession


class UnknownRobotError(LookupError):
    """The robot registry does not list this name."""


class SessionManager:
    """Owns shared stateless pools and manages N concurrent per-robot sessions."""

    def __init__(
        self,
        server_config: ServerConfig | None = None,
        *,
        calibration_store: LiveCalibrationStore | None = None,
        robot_registry: RobotRegistryConfig | None = None,
        gpu_pool: SharedGpuInferencePool | None = None,
        semantic_service: UnifiedSemanticService | None = None,
        clock_recorder: ClockRecorder | None = None,
    ) -> None:
        self.server_config = server_config or ServerConfig()
        self.calibration_store = calibration_store or LiveCalibrationStore()
        self.robot_registry = robot_registry or RobotRegistryConfig()
        self.gpu_pool = gpu_pool or SharedGpuInferencePool(self.server_config.gpu_pool)
        self.semantic_service = semantic_service or UnifiedSemanticService(self.server_config.semantic_vlm)
        self.faces = FaceLibrary(
            self.server_config.gallery.path,
            model=self.gpu_pool.config.face_reid.recognition_model,
            embed=self.gpu_pool.face_reid_backend.embed_crop,
        )
        service = self.server_config.service
        self.clock_recorder = clock_recorder or ClockRecorder(
            service.clock_log_path, max_log_mb=service.clock_log_max_mb
        )
        self.compat_adapter = (
            LegacyV2CompatAdapter(self.server_config.compat_v2)
            if self.server_config.compat_v2.enabled
            else None
        )
        self._lock = threading.RLock()
        self._sessions: dict[str, RobotSession] = {}

    def get_or_create(self, robot_id: str) -> RobotSession:
        rid = robot_id.strip()
        if not rid:
            raise ValueError("robot_id must be non-empty")
        with self._lock:
            existing = self._sessions.get(rid)
            if existing is not None:
                return existing
            if not self.robot_registry.knows(rid):
                raise UnknownRobotError(f"robot {rid!r} is not registered")
            if len(self._sessions) >= self.server_config.service.max_concurrent_robots:
                self._evict_idle_locked()
            if len(self._sessions) >= self.server_config.service.max_concurrent_robots:
                raise RuntimeError(
                    f"max_concurrent_robots ({self.server_config.service.max_concurrent_robots}) reached"
                )
            profile = self.robot_registry.profile_for(rid)
            session = RobotSession(
                rid,
                profile,
                gpu_pool=self.gpu_pool,
                semantic_service=self.semantic_service,
                faces=self.faces,
                calibration_store=self.calibration_store,
                clock_recorder=self.clock_recorder,
                compat_adapter=self.compat_adapter,
            )
            self._sessions[rid] = session
            return session

    def _evict_idle_locked(self) -> int:
        cutoff = time.monotonic() - self.server_config.service.session_idle_timeout_s
        stale = [rid for rid, sess in self._sessions.items() if sess.last_active_mono < cutoff]
        for rid in stale:
            self._sessions.pop(rid).cancel_background_tasks()
        return len(stale)

    def remove(self, robot_id: str) -> bool:
        with self._lock:
            sess = self._sessions.pop(robot_id, None)
            if sess is None:
                return False
            sess.cancel_background_tasks()
            return True

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return [sess.state_snapshot() for sess in self._sessions.values()]

    def health(self) -> dict[str, Any]:
        with self._lock:
            active_robots = sorted(self._sessions.keys())
        return {
            "status": "ok",
            "active_robots": len(active_robots),
            "max_concurrent_robots": self.server_config.service.max_concurrent_robots,
            "calibration_version": self.calibration_store.version,
            "gpu_pool": self.gpu_pool.stats(),
            "clock_summary": self.clock_recorder.summary(),
        }

    def close(self) -> None:
        with self._lock:
            for sess in self._sessions.values():
                sess.cancel_background_tasks()
            self._sessions.clear()
        self.gpu_pool.close()

    async def aclose(self) -> None:
        """Async teardown closing pooled VLM HTTP clients before sync resource cleanup."""
        await self.semantic_service.aclose()
        self.close()
