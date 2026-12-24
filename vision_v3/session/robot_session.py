"""Per-robot lightweight session coordinating FrameRing, 3D WorldState, Attention, and VLM."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from vision_v3.attention.engine import AttentionDecision, MultiPersonAttentionEngine
from vision_v3.compat.v2_adapter import LegacyV2CompatAdapter
from vision_v3.config import HostCalibrationConfig, LiveCalibrationStore, RobotProfile
from vision_v3.contracts.messages import (
    AsrEvent,
    EmbeddedTelemetry,
    GazeTargetCommand,
    VisionDirective,
    VisionFeedback,
)
from vision_v3.core.clock import ClockRecorder, PipelineSpan
from vision_v3.core.frame_ring import FrameRing
from vision_v3.core.types import Detection3D, FaceObservation, Person3D, StereoFrame, WorldSnapshot
from vision_v3.gallery.manager import MultiTenantGalleryManager
from vision_v3.inference.backends import DetPoseRawOutput
from vision_v3.inference.pool import SharedGpuInferencePool, build_stereo_input
from vision_v3.perception.fusion import PersonFaceReIDFusion
from vision_v3.perception.monocular import MonoDistanceSmoother, estimate_person_distance_mono
from vision_v3.perception.stereo import (
    camera_to_robot_angles,
    check_face_liveness,
    pixel_depth_to_vec3,
    sample_depth_median,
)
from vision_v3.perception.wholebody_geometry import (
    FacialCueTracker,
    LipActivityTracker,
    WaveActivityTracker,
    associate_held_objects_3d,
    estimate_head_pose,
    extract_hand_gestures,
)
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.trigger import SemanticTriggerPolicy


@dataclass(slots=True)
class FrameStepResult:
    snapshot: WorldSnapshot
    attention: AttentionDecision
    gaze_command: GazeTargetCommand
    feedback: VisionFeedback | None = None
    compat_v2: dict[str, Any] = field(default_factory=dict)
    clock_record: dict[str, Any] = field(default_factory=dict)


class RobotSession:
    """Pure-memory stateful session (~few MB) for one connected desktop robot."""

    def __init__(
        self,
        robot_id: str,
        profile: RobotProfile,
        *,
        gpu_pool: SharedGpuInferencePool,
        semantic_service: UnifiedSemanticService,
        gallery_manager: MultiTenantGalleryManager,
        calibration_store: LiveCalibrationStore,
        clock_recorder: ClockRecorder,
        compat_adapter: LegacyV2CompatAdapter | None = None,
        on_async_feedback: Callable[[WorldSnapshot, VisionFeedback], Any] | None = None,
    ) -> None:
        self.robot_id = robot_id
        self.profile = profile
        self.gpu_pool = gpu_pool
        self.semantic_service = semantic_service
        self.gallery_manager = gallery_manager
        self.calibration_store = calibration_store
        self.clock_recorder = clock_recorder
        self.compat_adapter = compat_adapter
        self._on_async_feedback = on_async_feedback
        self._feedback_listeners: list[Callable[[WorldSnapshot | None, VisionFeedback, str], Any]] = []
        self._gaze_listeners: list[Callable[[WorldSnapshot, AttentionDecision, str], Any]] = []

        self.frame_ring: FrameRing[WorldSnapshot] = FrameRing(maxlen=32)
        self.lip_tracker = LipActivityTracker()
        self.wave_tracker = WaveActivityTracker()
        self.facial_cue_tracker = FacialCueTracker()
        self.mono_distance_smoother = MonoDistanceSmoother()
        self.fusion = PersonFaceReIDFusion()
        self.attention = MultiPersonAttentionEngine(robot_id, profile)
        self.trigger_policy = SemanticTriggerPolicy()

        self._last_stereo_ms: int = 0
        self._last_face_reid_ms: int = 0
        self._face_reid_runs: int = 0
        self._face_reid_skips: int = 0
        self._last_depth_map: np.ndarray | None = None
        self._stereo_inflight: asyncio.Task[None] | None = None
        self._semantic_inflight: asyncio.Task[None] | None = None
        self._last_attention: AttentionDecision | None = None
        self._last_feedback: VisionFeedback | None = None
        self._pending_async_feedback: tuple[WorldSnapshot, VisionFeedback] | None = None
        self._last_active_mono: float = time.monotonic()
        self._frames_processed: int = 0
        self._frame_lock_loop: asyncio.AbstractEventLoop | None = None
        self._frame_lock: asyncio.Lock | None = None

    def _get_frame_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._frame_lock_loop is not loop or self._frame_lock is None:
            self._frame_lock_loop = loop
            self._frame_lock = asyncio.Lock()
        return self._frame_lock

    @property
    def last_active_mono(self) -> float:
        return self._last_active_mono

    def update_telemetry(self, telemetry: EmbeddedTelemetry) -> None:
        self._last_active_mono = time.monotonic()
        self.attention.update_telemetry(telemetry)

    def set_async_feedback_handler(
        self, handler: Callable[[WorldSnapshot, VisionFeedback], Any] | None
    ) -> None:
        """Register or replace the real-time async feedback push callback (e.g. WebSocket)."""
        self._on_async_feedback = handler

    def clear_async_feedback_handler(
        self, handler: Callable[[WorldSnapshot, VisionFeedback], Any]
    ) -> None:
        """Clear callback only if it is still the active handler (safe across WS reconnects)."""
        if self._on_async_feedback is handler:
            self._on_async_feedback = None

    def add_feedback_listener(
        self, listener: Callable[[WorldSnapshot | None, VisionFeedback, str], Any]
    ) -> None:
        """Subscribe a fan-out listener (e.g. Brain WS) for all VisionFeedback events."""
        if listener not in self._feedback_listeners:
            self._feedback_listeners.append(listener)

    def remove_feedback_listener(
        self, listener: Callable[[WorldSnapshot | None, VisionFeedback, str], Any]
    ) -> None:
        try:
            self._feedback_listeners.remove(listener)
        except ValueError:
            pass

    def add_gaze_listener(
        self, listener: Callable[[WorldSnapshot, AttentionDecision, str], Any]
    ) -> None:
        """Subscribe a fan-out listener (e.g. Brain/Robot WS) for GazeTargetCommand updates."""
        if listener not in self._gaze_listeners:
            self._gaze_listeners.append(listener)

    def remove_gaze_listener(
        self, listener: Callable[[WorldSnapshot, AttentionDecision, str], Any]
    ) -> None:
        try:
            self._gaze_listeners.remove(listener)
        except ValueError:
            pass

    async def _broadcast_feedback(
        self, snapshot: WorldSnapshot | None, fb: VisionFeedback, source: str
    ) -> None:
        coros = []
        for listener in list(self._feedback_listeners):
            try:
                maybe_coro = listener(snapshot, fb, source)
                if asyncio.iscoroutine(maybe_coro):
                    coros.append(maybe_coro)
            except Exception:
                continue
        if coros:
            await asyncio.gather(*coros, return_exceptions=True)

    async def _broadcast_gaze(
        self, snapshot: WorldSnapshot, attention: AttentionDecision, source: str
    ) -> None:
        coros = []
        for listener in list(self._gaze_listeners):
            try:
                maybe_coro = listener(snapshot, attention, source)
                if asyncio.iscoroutine(maybe_coro):
                    coros.append(maybe_coro)
            except Exception:
                continue
        if coros:
            await asyncio.gather(*coros, return_exceptions=True)

    def _should_run_face_reid(
        self,
        det_out: DetPoseRawOutput,
        now_ms: int,
        cal: HostCalibrationConfig,
    ) -> bool:
        """Gate per-frame FaceReID: skip stably identified tracks (identified_refresh_ms) and
        throttle already-checked anonymous/no-face tracks (unidentified_refresh_ms), while waking
        immediately for newcomers, pending vote accumulation, or crowd overlap.
        """
        cfg_fr = self.gpu_pool.config.face_reid
        id_refresh_ms = cfg_fr.identified_refresh_ms
        unid_refresh_ms = cfg_fr.unidentified_refresh_ms
        if id_refresh_ms <= 0 and unid_refresh_ms <= 0:
            return True
        people = det_out.people[: self.gpu_pool.config.det_pose.max_people_per_frame]
        if not people:
            return False
        if self._last_face_reid_ms <= 0 or now_ms < self._last_face_reid_ms:
            return True
        elapsed_ms = now_ms - self._last_face_reid_ms
        if id_refresh_ms > 0 and elapsed_ms >= id_refresh_ms:
            return True
        prev_snap = self.frame_ring.latest()
        if prev_snap is None or not prev_snap.people:
            return True
        # Always run immediately if any two bodies overlap closely
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                if people[i].box.iou(people[j].box) >= cal.identity.crowd_iou:
                    return True

        prev_tracked = [p for p in prev_snap.people if p.body_box is not None and p.liveness_ok]
        if len(people) > len(prev_tracked):
            return True

        used_prev: set[int] = set()
        all_identified = True
        for raw_p in people:
            best_idx: int | None = None
            best_score = -1.0
            for idx, prev_p in enumerate(prev_tracked):
                if idx in used_prev or prev_p.body_box is None:
                    continue
                if raw_p.track_id is not None and prev_p.body_track_id == raw_p.track_id:
                    best_idx = idx
                    best_score = 2.0
                    break
                iou = raw_p.box.iou(prev_p.body_box)
                if iou >= 0.45 and iou > best_score:
                    best_idx = idx
                    best_score = iou
            if best_idx is None:
                return True  # brand-new person entered -> wake FaceReID immediately
            used_prev.add(best_idx)
            matched_prev = prev_tracked[best_idx]
            if matched_prev.identity_state == "pending" or self.fusion.has_face_conflict(matched_prev.person_id):
                return True  # actively accumulating face votes or verifying a contradicting clear face
            if not (matched_prev.identity_state == "identified" and matched_prev.name):
                all_identified = False

        if all_identified:
            return id_refresh_ms <= 0 or elapsed_ms >= id_refresh_ms
        # Every person matches a non-pending anonymous/no-face track -> throttle by unidentified_refresh_ms
        return unid_refresh_ms <= 0 or elapsed_ms >= unid_refresh_ms

    async def process_frame(self, frame: StereoFrame) -> FrameStepResult:
        """Process one frame for this robot (serialized per-robot across reconnects/HTTP+WS)."""
        async with self._get_frame_lock():
            return await self._process_frame_locked(frame)

    async def _process_frame_locked(self, frame: StereoFrame) -> FrameStepResult:
        self._last_active_mono = time.monotonic()
        cal = self.calibration_store.current
        span = PipelineSpan(robot_id=self.robot_id, frame_id=frame.frame_id, trigger="frame")
        span.record("capture_age_ms", max(0.0, float(frame.received_ts_ms - frame.device_ts_ms)))

        # Decide whether to run stereo depth on this frame (skipped cleanly when stereo backend is disabled)
        stereo_interval_ms = 1000.0 / max(1.0, self.gpu_pool.config.stereo_depth.target_hz)
        stereo_due = (
            self.gpu_pool.stereo_batcher is not None
            and frame.is_stereo
            and frame.right_bgr is not None
            and (
                self._last_depth_map is None
                or frame.device_ts_ms < self._last_stereo_ms
                or (frame.device_ts_ms - self._last_stereo_ms) >= stereo_interval_ms
            )
        )
        # First frame always awaits stereo synchronously so Frame 1 immediately has metric 3D depth;
        # steady-state frames may refresh stereo asynchronously when async_stereo=True.
        run_stereo_sync = stereo_due and (
            self._last_depth_map is None or not self.gpu_pool.config.stereo_depth.async_stereo
        )
        if stereo_due and not run_stereo_sync and frame.right_bgr is not None and self.gpu_pool.stereo_batcher is not None:
            stereo_batcher = self.gpu_pool.stereo_batcher
            if self._stereo_inflight is None or self._stereo_inflight.done():
                stereo_req = build_stereo_input(frame, self.profile.stereo)
                stereo_ts = frame.device_ts_ms

                async def _bg_stereo() -> None:
                    try:
                        res = await stereo_batcher.submit(stereo_req)
                        self._last_depth_map = res.value.depth_map_m
                        self._last_stereo_ms = stereo_ts
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        return

                self._stereo_inflight = asyncio.create_task(_bg_stereo())

        # 1. Shared GPU fast inference (DetPose || Stereo -> gated FaceReID)
        fast = await self.gpu_pool.infer_frame(
            frame,
            self.profile.stereo,
            run_stereo=run_stereo_sync,
            should_run_face_reid=lambda det_out: self._should_run_face_reid(det_out, frame.device_ts_ms, cal),
        )
        span.record("batch_queue_ms", fast.max_queue_wait_ms)
        span.record("fast_infer_ms", fast.total_infer_ms)

        if fast.face_reid is not None:
            self._last_face_reid_ms = frame.device_ts_ms
            self._face_reid_runs += 1
        elif fast.det_pose.value.people:
            self._face_reid_skips += 1

        if fast.stereo_depth is not None:
            self._last_depth_map = fast.stereo_depth.value.depth_map_m
            self._last_stereo_ms = frame.device_ts_ms
        depth_map = self._last_depth_map

        # 2. Host-side 3D stereo / monocular RGB projection, whole-body geometry, ReID fusion & attention
        with span.measure("fusion_attn_ms"):
            w, h = frame.width, frame.height
            people: list[Person3D] = []
            reid_list = fast.face_reid.value.body_reid_embeddings if fast.face_reid is not None else []
            for idx, raw_p in enumerate(fast.det_pose.value.people):
                reid_emb = reid_list[idx] if idx < len(reid_list) else None
                pid = f"person_{raw_p.track_id}" if raw_p.track_id is not None else f"person_tmp_{idx + 1}"
                p = Person3D(
                    person_id=pid,
                    body_track_id=raw_p.track_id,
                    body_box=raw_p.box.clipped(w, h),
                    confidence=raw_p.confidence,
                    keypoints=raw_p.keypoints,
                    reid_embedding=reid_emb,
                )
                p.head_pose = estimate_head_pose(
                    p.keypoints,
                    frame_width=w,
                    frame_height=h,
                    profile=self.profile.stereo,
                    thresholds=cal.wholebody,
                )
                gestures, finger_ratio = extract_hand_gestures(p.keypoints, p.body_box, cal.wholebody)
                p.gestures = gestures
                p.finger_length_ratio = finger_ratio
                people.append(p)

            faces: list[FaceObservation] = []
            if fast.face_reid is not None:
                for rf in fast.face_reid.value.faces:
                    live_ok, depth_std = check_face_liveness(
                        depth_map,
                        rf.box,
                        frame_width=w,
                        frame_height=h,
                        min_depth_std_m=cal.stereo.liveness_min_depth_std_m,
                        min_m=cal.stereo.near_field_min_m,
                        max_m=cal.stereo.near_field_max_m,
                    )
                    faces.append(
                        FaceObservation(
                            box=rf.box.clipped(w, h),
                            confidence=rf.confidence,
                            embedding=rf.embedding,
                            landmarks5=rf.landmarks5,
                            liveness_depth_std_m=depth_std,
                            liveness_ok=live_ok,
                        )
                    )

            tenant = self.profile.tenant_id
            people = self.fusion.update(
                people=people,
                faces=faces,
                now_ms=frame.device_ts_ms,
                thresholds=cal.identity,
                matcher=lambda emb: self.gallery_manager.match(tenant, emb),
                face_reid_skipped=(fast.face_reid is None),
            )

            # Assign metric 3D coordinates (stereo depth if available, else smoothed monocular biometric prior)
            active_ids: set[str] = set()
            for p in people:
                active_ids.add(p.person_id)
                anchor_box = p.body_box or (p.face.box if p.face else None)
                if anchor_box is not None and anchor_box.is_valid():
                    cx, cy = anchor_box.center
                    z_m = sample_depth_median(
                        depth_map,
                        anchor_box,
                        frame_width=w,
                        frame_height=h,
                        min_m=cal.stereo.near_field_min_m,
                        max_m=cal.stereo.near_field_max_m,
                    )
                    if z_m is not None:
                        p.depth_source = "stereo"
                    elif cal.mono.enabled:
                        raw_mono_z = estimate_person_distance_mono(
                            p,
                            self.profile.stereo,
                            frame_width=w,
                            frame_height=h,
                            thresholds=cal.mono,
                        )
                        if raw_mono_z is not None:
                            z_m = self.mono_distance_smoother.update(
                                p.person_id, raw_mono_z, alpha=cal.mono.distance_ema_alpha
                            )
                            p.depth_source = "mono_prior"

                    if z_m is not None:
                        vec = pixel_depth_to_vec3(
                            cx, cy, z_m, self.profile.stereo, frame_width=w, frame_height=h
                        )
                        if vec is not None:
                            p.position_3d = vec
                            az, el = camera_to_robot_angles(
                                vec,
                                neck_yaw_deg=frame.neck_yaw_deg,
                                neck_pitch_deg=frame.neck_pitch_deg,
                                profile=self.profile.stereo,
                            )
                            p.body_azimuth_deg = az
                            p.body_elevation_deg = el
                    else:
                        # Direction-only fallback when neither depth nor biometric landmarks are available
                        mono_vec = pixel_depth_to_vec3(
                            cx, cy, 1.5, self.profile.stereo, frame_width=w, frame_height=h
                        )
                        if mono_vec is not None:
                            az, el = camera_to_robot_angles(
                                mono_vec,
                                neck_yaw_deg=frame.neck_yaw_deg,
                                neck_pitch_deg=frame.neck_pitch_deg,
                                profile=self.profile.stereo,
                            )
                            p.body_azimuth_deg = az
                            p.body_elevation_deg = el

                p.lip_activity = self.lip_tracker.update(
                    p.person_id,
                    p.keypoints,
                    cal.wholebody,
                    head_pose=p.head_pose,
                    face_box=(p.face.box if p.face is not None else None),
                )
                p.wave_activity = self.wave_tracker.update(
                    p.person_id, p.keypoints, p.body_box, p.gestures, cal.wholebody
                )
                if p.wave_activity.is_waving and "waving" not in p.gestures:
                    p.gestures.append("waving")
                p.facial_cue = self.facial_cue_tracker.update(
                    p.person_id, p.keypoints, cal.wholebody, head_pose=p.head_pose
                )
            self.lip_tracker.prune(active_ids)
            self.wave_tracker.prune(active_ids)
            self.facial_cue_tracker.prune(active_ids)
            self.mono_distance_smoother.prune(active_ids)

            objects = [
                Detection3D(label=o.label, box=o.box.clipped(w, h), confidence=o.confidence, track_id=o.track_id)
                for o in fast.det_pose.value.objects
            ]
            associate_held_objects_3d(
                people,
                objects,
                depth_map,
                self.profile.stereo,
                frame_width=w,
                frame_height=h,
                contact_threshold_m=cal.stereo.hand_object_contact_m,
                min_m=cal.stereo.near_field_min_m,
                max_m=cal.stereo.near_field_max_m,
                mono_thresholds=cal.mono,
            )

            snapshot = WorldSnapshot(
                robot_id=self.robot_id,
                frame=frame,
                people=people,
                objects=objects,
                depth_map_m=depth_map,
                timings_ms=dict(span.stages),
            )
            self.frame_ring.push(snapshot)
            attention = self.attention.step(snapshot, calibration=cal)
            self._last_attention = attention
        await self._broadcast_gaze(snapshot, attention, "frame")

        # 3. Event-driven slow semantic VLM (only runs on scene_change / heartbeat)
        feedback: VisionFeedback | None = None
        feedback_snapshot: WorldSnapshot = snapshot
        async_semantic = self.semantic_service.config.async_frame_semantic
        trig = self.trigger_policy.evaluate_frame(
            snapshot,
            attention.events,
            thresholds=cal.semantic_trigger,
            busy=async_semantic and self._semantic_inflight is not None and not self._semantic_inflight.done(),
        )
        if trig.should_run and trig.trigger is not None:
            trig_kind = trig.trigger
            # Lead with the events that caused this call: they may have been raised a few frames ago
            sem_attention = replace(
                attention, events=[*trig.events, *(e for e in attention.events if e not in trig.events)]
            )
            if async_semantic:
                span.record("semantic_ms", 0.0)

                async def _bg_semantic() -> None:
                    bg_span = PipelineSpan(
                        robot_id=self.robot_id,
                        frame_id=snapshot.frame.frame_id,
                        trigger=trig_kind,
                    )
                    try:
                        with bg_span.measure("semantic_ms"):
                            fb = await self.semantic_service.analyze(
                                snapshot,
                                sem_attention,
                                trigger=trig_kind,
                                calibration=cal,
                            )
                        self._last_feedback = fb
                        self.clock_recorder.commit(bg_span)
                        delivered = False
                        handler = self._on_async_feedback
                        if handler is not None:
                            try:
                                maybe_coro = handler(snapshot, fb)
                                res = await maybe_coro if asyncio.iscoroutine(maybe_coro) else maybe_coro
                                delivered = True if res is None else bool(res)
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                delivered = False
                        if not delivered:
                            self._pending_async_feedback = (snapshot, fb)
                        await self._broadcast_feedback(snapshot, fb, "async_frame")
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        return

                self._semantic_inflight = asyncio.create_task(_bg_semantic())
            else:
                with span.measure("semantic_ms"):
                    feedback = await self.semantic_service.analyze(
                        snapshot,
                        sem_attention,
                        trigger=trig_kind,
                        calibration=cal,
                    )
                    self._last_feedback = feedback
                await self._broadcast_feedback(snapshot, feedback, trig_kind)
        else:
            span.record("semantic_ms", 0.0)

        # Drain completed background semantic feedback on the next frame without blocking fast loop
        if feedback is None and self._pending_async_feedback is not None:
            feedback_snapshot, feedback = self._pending_async_feedback
            self._pending_async_feedback = None

        # 4. Dispatch & v2 compat projection
        compat_payloads: dict[str, Any] = {}
        with span.measure("dispatch_ms"):
            if self.compat_adapter is not None:
                target_id = attention.command.target_person_id
                emo = None
                if self._last_feedback is not None:
                    emo = (
                        self._last_feedback.person_emotions.get(target_id)
                        if target_id
                        else None
                    ) or self._last_feedback.emotion
                compat_payloads["vision_people"] = self.compat_adapter.vision_people(snapshot, attention)
                compat_payloads["legacy_face"] = self.compat_adapter.legacy_face(snapshot, attention, emotion=emo)
                compat_payloads["legacy_gesture"] = self.compat_adapter.legacy_gesture(snapshot, attention)
                if feedback is not None:
                    compat_payloads["visualllm_v2"] = self.compat_adapter.visualllm_v2(feedback_snapshot, feedback)

        self._frames_processed += 1
        clock_record = self.clock_recorder.commit(span)
        return FrameStepResult(
            snapshot=snapshot,
            attention=attention,
            gaze_command=attention.command,
            feedback=feedback,
            compat_v2=compat_payloads,
            clock_record=clock_record,
        )

    async def handle_asr(self, asr: AsrEvent, *, wait_frame_timeout_s: float = 0.25) -> VisionFeedback | None:
        """Condition attention and run ASR-aligned unified VLM semantic feedback."""
        self._last_active_mono = time.monotonic()
        cal = self.calibration_store.current
        self.attention.update_asr(asr)

        # Fast side-effect-free precheck rejects empty/partial/duplicate ASR immediately without waiting 250ms
        pre_trig = self.trigger_policy.evaluate_asr(
            asr, now_ms=asr.ts_ms, thresholds=cal.semantic_trigger, commit=False
        )
        if not pre_trig.should_run:
            return None

        # Align frame with ASR timestamp before committing trigger timestamps so an empty ring never suppresses scene_change
        snapshot = self.frame_ring.shows_after(max(0, asr.ts_ms - 250))
        if snapshot is None:
            snapshot = await self.frame_ring.wait_after(
                max(0, asr.ts_ms - 250),
                require_head_still=False,
                timeout_s=wait_frame_timeout_s,
            )
        if snapshot is None:
            snapshot = self.frame_ring.latest()
        if snapshot is None:
            return None

        trig = self.trigger_policy.evaluate_asr(
            asr, now_ms=asr.ts_ms, thresholds=cal.semantic_trigger, commit=True
        )
        if not trig.should_run:
            return None

        span = PipelineSpan(robot_id=self.robot_id, frame_id=snapshot.frame.frame_id, trigger="asr")
        span.metadata["utterance_id"] = asr.utterance_id
        with span.measure("fusion_attn_ms"):
            attention = self.attention.step(snapshot, calibration=cal)
            self._last_attention = attention
        with span.measure("semantic_ms"):
            feedback = await self.semantic_service.analyze(
                snapshot,
                attention,
                trigger="asr",
                calibration=cal,
                asr=asr,
            )
        self.clock_recorder.commit(span)
        if not asr.is_final and self.trigger_policy.is_finalized(asr.utterance_id):
            # The full sentence arrived meanwhile and gets its own answer; drop this half-sentence one
            return None
        self._last_feedback = feedback
        await self._broadcast_feedback(snapshot, feedback, "asr")
        return feedback

    async def handle_directive(self, directive: VisionDirective) -> dict[str, Any]:
        self._last_active_mono = time.monotonic()
        cal = self.calibration_store.current
        self.attention.apply_directive(directive, calibration=cal)
        snapshot = self.frame_ring.latest()
        result: dict[str, Any] = {"ok": True, "request_id": directive.request_id, "action": directive.action}
        if snapshot is not None:
            attention = self.attention.step(snapshot, calibration=cal)
            self._last_attention = attention
            result["gaze_target"] = attention.command.model_dump()
            if directive.action in ("look_at", "release_gaze", "cancel_directive"):
                await self._broadcast_gaze(snapshot, attention, "directive")
            trig = self.trigger_policy.evaluate_directive(directive, now_ms=directive.ts_ms)
            if trig.should_run:
                fb = await self.semantic_service.analyze(
                    snapshot,
                    attention,
                    trigger="directive",
                    calibration=cal,
                    directive=directive,
                )
                self._last_feedback = fb
                result["feedback"] = fb.model_dump()
                await self._broadcast_feedback(snapshot, fb, "directive")
        return result

    def cancel_background_tasks(self) -> None:
        """Cancel any in-flight background stereo/semantic tasks safely from any thread."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        for attr in ("_stereo_inflight", "_semantic_inflight"):
            task = getattr(self, attr, None)
            setattr(self, attr, None)
            if task is None or task.done():
                continue
            try:
                task_loop = task.get_loop()
                if running_loop is task_loop:
                    task.cancel()
                elif not task_loop.is_closed():
                    task_loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def state_snapshot(self) -> dict[str, Any]:
        snap = self.frame_ring.latest()
        return {
            "robot_id": self.robot_id,
            "tenant_id": self.profile.tenant_id,
            "mic_mount": self.profile.mic_mount,
            "frames_processed": self._frames_processed,
            "face_reid_runs": self._face_reid_runs,
            "face_reid_skips": self._face_reid_skips,
            "frame_ring": self.frame_ring.stats(),
            "gaze_target": self._last_attention.command.model_dump() if self._last_attention else None,
            "latest_feedback": self._last_feedback.model_dump() if self._last_feedback else None,
            "people_count": len(snap.people) if snap else 0,
        }
