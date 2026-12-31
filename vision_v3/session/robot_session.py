"""Per-robot lightweight session coordinating FrameRing, 3D WorldState, Attention, and VLM."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal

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
from vision_v3.gallery import enrollment as learning
from vision_v3.gallery import FaceLibrary, clean_name
from vision_v3.inference.backends import DetPoseRawOutput
from vision_v3.inference.pool import SharedGpuInferencePool, build_stereo_input
from vision_v3.perception.camera_motion import CameraMotion
from vision_v3.perception.fusion import PersonFaceReIDFusion
from vision_v3.perception.monocular import HeldObjectFilter, MonoDistanceSmoother, estimate_person_distance_mono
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
from vision_v3.semantic.annoyance import AnnoyanceCheck
from vision_v3.semantic.service import Exchange, UnifiedSemanticService, face_closeup
from vision_v3.semantic.trigger import SemanticTriggerPolicy
from vision_v3.session.look_slot import LookSlot
from vision_v3.session.views import choose_view, image_sharpness, who_was_speaking

NO_FRAME_AFTER_MS = 3_000  # a camera silent for this long is down; its last frame is not "now"
FOLLOW_UP_MS = 30_000  # "那这个呢" refers to a question at most this old
DRAFT_MS = 3_000  # the same sentence, complete now, comes at most this much later
VIDEO_DELAY_MS = 200  # from the camera to V3; whatever arrives sooner was taken before the request


def _words(text: str) -> str:
    """The text without punctuation and spaces: recognisers add those only when a sentence is complete."""
    return "".join(filter(str.isalnum, text))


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
        faces: FaceLibrary,
        calibration_store: LiveCalibrationStore,
        clock_recorder: ClockRecorder,
        compat_adapter: LegacyV2CompatAdapter | None = None,
        on_async_feedback: Callable[[WorldSnapshot, VisionFeedback], Any] | None = None,
    ) -> None:
        self.robot_id = robot_id
        self.profile = profile
        self.gpu_pool = gpu_pool
        self.semantic_service = semantic_service
        self.faces = faces
        self.calibration_store = calibration_store
        self.clock_recorder = clock_recorder
        self.compat_adapter = compat_adapter
        self._on_async_feedback = on_async_feedback
        self._feedback_listeners: list[Callable[[WorldSnapshot | None, VisionFeedback, str], Any]] = []
        self._gaze_listeners: list[Callable[[WorldSnapshot, AttentionDecision, str], Any]] = []

        # Everything that arrives is timed with this one clock, never with the sender's: robot, brain
        # and V3 clocks are not synchronised. Replays substitute their own.
        self.clock_ms: Callable[[], int] = lambda: int(time.monotonic() * 1000)
        self.frame_ring: FrameRing[WorldSnapshot] = FrameRing()
        self.lip_tracker = LipActivityTracker()
        self.wave_tracker = WaveActivityTracker()
        self.facial_cue_tracker = FacialCueTracker()
        self._usual_faces: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}  # taken at, the one before, the last one
        self.mono_distance_smoother = MonoDistanceSmoother()
        self.held_objects = HeldObjectFilter()
        self.fusion = PersonFaceReIDFusion()
        self.camera_motion = CameraMotion()
        self.attention = MultiPersonAttentionEngine(robot_id, profile)
        self.trigger_policy = SemanticTriggerPolicy()

        self._last_stereo_ms: int = 0
        self._last_face_reid_ms: int = 0
        self._face_reid_runs: int = 0
        self._face_reid_skips: int = 0
        self._last_depth_map: np.ndarray | None = None
        self._stereo_inflight: asyncio.Task[None] | None = None
        self._looks: LookSlot[VisionFeedback] = LookSlot()
        self._semantic_inflight: asyncio.Task[None] | None = None  # delivers the running background look
        self._exchanges: deque[list[Any]] = deque(maxlen=3)  # when, what the user said, what was answered
        self._annoyance = AnnoyanceCheck()
        self._enrollment: learning.Enrollment | None = None  # whose face is being learned right now
        self._last_attention: AttentionDecision | None = None
        self._last_feedback: VisionFeedback | None = None
        self._times_forgotten = 0  # what the face library said when these were last cleared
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

    @property
    def sends_positions(self) -> bool:
        """Whether anybody is told where people are; can be switched while V3 is running."""
        return self.calibration_store.current.attention.send_gaze_target

    def update_telemetry(self, telemetry: EmbeddedTelemetry) -> None:
        self._last_active_mono = time.monotonic()
        newest = self.frame_ring.latest()
        if newest is not None:  # its age is judged against the frames, which may carry another clock
            telemetry = telemetry.model_copy(update={"device_ts_ms": newest.frame.device_ts_ms})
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
        if self._enrollment is not None:
            return True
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
        arrived_ms = self.clock_ms()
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
            boxes = [p.body_box for p in people if p.body_box is not None]
            turning = self.camera_motion.is_turning(frame.left_bgr, boxes, frame.device_ts_ms)
            people = self.fusion.update(
                people=people,
                faces=faces,
                now_ms=frame.device_ts_ms,
                thresholds=cal.identity,
                matcher=lambda emb: self.faces.match(tenant, emb),
                is_known=lambda name: self.faces.knows(tenant, name),
                face_reid_skipped=(fast.face_reid is None),
                head_moving=turning or frame.head_moving,
            )
            if self._enrollment is not None and not frame.head_moving:
                self._enrollment.look(
                    people, frame.device_ts_ms, same_face=cal.identity.face_similarity_threshold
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
                    p.person_id, p.keypoints, cal.wholebody, now_ms=frame.device_ts_ms, head_pose=p.head_pose
                )
                self._compare_with_usual_face(p, frame)
            self.lip_tracker.prune(active_ids)
            self.wave_tracker.prune(active_ids)
            self.facial_cue_tracker.prune(active_ids)
            self._usual_faces = {pid: faces for pid, faces in self._usual_faces.items() if pid in active_ids}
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
            self.held_objects.update(people, objects, frame.device_ts_ms)

            snapshot = WorldSnapshot(
                robot_id=self.robot_id,
                frame=frame,
                people=people,
                objects=objects,
                depth_map_m=depth_map,
                timings_ms=dict(span.stages),
                arrived_ms=arrived_ms,
                sharpness=image_sharpness(frame.left_bgr),
            )
            attention = self.attention.step(snapshot, calibration=cal)
            self._last_attention = snapshot.attention = attention
            self.frame_ring.push(snapshot)
        await self._broadcast_gaze(snapshot, attention, "frame")

        # 3. Background look when the scene changed or the last description got old
        feedback: VisionFeedback | None = None
        feedback_snapshot: WorldSnapshot = snapshot
        trig = self.trigger_policy.evaluate_frame(
            snapshot,
            attention.events,
            thresholds=cal.semantic_trigger,
            busy=self._looks.busy or self.semantic_service.background_full,
            interruptible=self._looks.busy and not self._looks.answering,
        )
        if trig.should_run and trig.trigger is not None and trig.view is not None:
            # Lead with the events that caused this look: they may have been raised a few frames ago
            view = trig.view
            events = [*trig.events, *(e for e in view.attention.events if e not in trig.events)]
            look = self._looks.start(self._look(view, trigger=trig.trigger, events=events))
            if self.semantic_service.config.async_frame_semantic:
                span.record("semantic_ms", 0.0)
                self._semantic_inflight = asyncio.create_task(self._deliver_background(look, view))
            else:
                with span.measure("semantic_ms"):
                    feedback = await self._looks.result(look)
                if feedback is not None:
                    self.trigger_policy.background_finished()
                    self._last_feedback, feedback_snapshot = feedback, view
                    await self._broadcast_feedback(view, feedback, trig.trigger)
        else:
            span.record("semantic_ms", 0.0)

        # Drain completed background semantic feedback on the next frame without blocking fast loop
        if feedback is None and self._pending_async_feedback is not None:
            feedback_snapshot, feedback = self._pending_async_feedback
            self._pending_async_feedback = None

        # 4. Dispatch & v2 compat projection
        with span.measure("dispatch_ms"):
            compat_payloads = self.compat_payloads(snapshot, attention)
            if self.compat_adapter is not None and feedback is not None:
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

    def _compare_with_usual_face(self, person: Person3D, frame: StereoFrame) -> None:
        """Remember what a face usually looks like, and hand that along when its expression changes."""
        cue, faces = person.facial_cue, self._usual_faces.get(person.person_id)
        if cue is None:
            return
        if cue.changed and faces is not None:
            person.usual_face = faces[1]  # a second or two old. The last one may show the beginning of a smile
        elif cue.as_usual and (faces is None or not 0 <= frame.device_ts_ms - faces[0] < 1000):
            closeup = face_closeup(frame.left_bgr, person)
            if closeup is not None:
                closeup = closeup.copy()  # not the whole picture
                self._usual_faces[person.person_id] = (frame.device_ts_ms, faces[2] if faces else closeup, closeup)

    def compat_payloads(self, snapshot: WorldSnapshot, attention: AttentionDecision) -> dict[str, Any]:
        """The v2 messages with this frame's positions; none while positions are not sent."""
        if self.compat_adapter is None or not self.sends_positions:
            return {}
        emotion = None
        if self._last_feedback is not None:
            target_id = attention.command.target_person_id
            emotion = self._last_feedback.person_emotions.get(target_id or "") or self._last_feedback.emotion
        return {
            "vision_people": self.compat_adapter.vision_people(snapshot, attention),
            "legacy_face": self.compat_adapter.legacy_face(snapshot, attention, emotion=emotion),
            "legacy_gesture": self.compat_adapter.legacy_gesture(snapshot, attention),
        }

    async def _look(
        self,
        view: WorldSnapshot,
        *,
        trigger: Literal["asr", "scene_change", "directive", "heartbeat"],
        events: list[str] | None = None,
        asr: AsrEvent | None = None,
        directive: VisionDirective | None = None,
        speaker: Person3D | None = None,
        previous: Exchange | None = None,
    ) -> VisionFeedback:
        tenant = self.profile.tenant_id
        attention: AttentionDecision = view.attention
        if events is not None:
            attention = replace(attention, events=events)
        if speaker is not None:
            attention = replace(attention, active_speaker=speaker)
        span = PipelineSpan(robot_id=self.robot_id, frame_id=view.frame.frame_id, trigger=trigger)
        if asr is not None:
            span.metadata["utterance_id"] = asr.utterance_id
        with span.measure("semantic_ms"):
            while True:
                times_forgotten = self.faces.times_forgotten(tenant)
                for person in view.people:  # the frame may be older than the wish to be forgotten
                    if person.name is not None and not self.faces.knows(tenant, person.name):
                        person.name, person.identity_state, person.identity_confidence = None, "unknown", None
                feedback = await self.semantic_service.analyze(
                    view,
                    attention,
                    trigger=trigger,
                    calibration=self.calibration_store.current,
                    asr=asr,
                    directive=directive,
                    previous=previous,
                    annoyance=self._annoyance,
                )
                if self.faces.times_forgotten(tenant) == times_forgotten:
                    break
                previous = None  # somebody was forgotten meanwhile, and both answers may name them
        self.clock_recorder.commit(span)
        return feedback

    async def _deliver_background(self, look: asyncio.Task[VisionFeedback], snapshot: WorldSnapshot) -> None:
        feedback = await self._looks.result(look)
        if feedback is None:
            return  # a question or something urgent took over
        self.trigger_policy.background_finished()
        self._last_feedback = feedback
        delivered = False
        if self._on_async_feedback is not None:
            try:
                result = self._on_async_feedback(snapshot, feedback)
                if asyncio.iscoroutine(result):
                    result = await result
                delivered = result is None or bool(result)
            except Exception:
                delivered = False
        if not delivered:
            self._pending_async_feedback = (snapshot, feedback)
        await self._broadcast_feedback(snapshot, feedback, "async_frame")

    async def _answer(
        self,
        view: WorldSnapshot | None,
        question: str,
        *,
        source: Literal["asr", "directive"],
        asr: AsrEvent | None = None,
        directive: VisionDirective | None = None,
        speaker: Person3D | None = None,
        taken_after_ms: int | None = None,
    ) -> VisionFeedback | None:
        """Look at ``view``, or at the next still frame taken after ``taken_after_ms``.

        None if a newer question replaced this one before it was answered.
        """
        now_ms = self.clock_ms()
        self._drop_texts_about_the_forgotten()
        # To save time a brain may send a sentence before it is sure to be complete, and once more when it
        # is. The first half is no exchange of its own: “上一句（0秒前）用户说‘你看我手里拿’” only confuses.
        if self._exchanges:
            asked_ms, text, _answer = self._exchanges[-1]
            if now_ms - asked_ms <= DRAFT_MS and _words(question).startswith(_words(text)):
                self._exchanges.pop()
        # The same question again means that the head has turned since: the old answer would mislead
        previous = next(
            (
                Exchange(text, answer, seconds_ago=round((now_ms - asked_ms) / 1000))
                for asked_ms, text, answer in reversed(self._exchanges)
                if text != question and now_ms - asked_ms <= FOLLOW_UP_MS
            ),
            None,
        )
        exchange = [now_ms, question, ""]
        self._exchanges.append(exchange)
        self.trigger_policy.question_asked(
            interrupted_background=self._looks.busy and not self._looks.answering
        )

        async def look() -> VisionFeedback:
            nonlocal view
            if taken_after_ms is not None:
                view = await self._still_view_after(taken_after_ms)
            if view is None:
                return self._no_frame_feedback(source, asr, directive)
            newest = self.frame_ring.latest() or view  # only now: the camera may just have come back
            self.trigger_policy.shown_to_model(view.attention.events, newest.frame.device_ts_ms)
            return await self._look(
                view, trigger=source, asr=asr, directive=directive, speaker=speaker, previous=previous
            )

        feedback = await self._looks.result(self._looks.start(look(), question=True))
        if feedback is None:
            return None
        exchange[2] = feedback.semantic_answer
        self._last_feedback = feedback
        await self._broadcast_feedback(view, feedback, source)
        return feedback

    def _no_frame_feedback(
        self,
        trigger: Literal["asr", "directive"],
        asr: AsrEvent | None,
        directive: VisionDirective | None,
    ) -> VisionFeedback:
        """Tell the asker at once that there is no picture, instead of letting them wait for one."""
        return VisionFeedback(
            robot_id=self.robot_id,
            frame_id=0,
            device_ts_ms=0,
            generated_ts_ms=int(time.time() * 1000),
            trigger=trigger,
            status="failed",
            error="no_frame",
            utterance_id=asr.utterance_id if asr else None,
            request_id=directive.request_id if directive else None,
        )

    def _current_view(self) -> WorldSnapshot | None:
        """The newest frame, unless the camera has gone silent."""
        newest = self.frame_ring.latest()
        if newest is None or self.clock_ms() - newest.arrived_ms > NO_FRAME_AFTER_MS:
            return None
        return newest

    async def _still_view_after(self, taken_after_ms: int) -> WorldSnapshot | None:
        """The next frame taken after this moment, preferably one on which the head is not moving."""
        arrived_after_ms = taken_after_ms + VIDEO_DELAY_MS
        still = await self.frame_ring.wait_for(
            lambda v: v.arrived_ms > arrived_after_ms and not v.frame.head_moving, timeout_s=1.0
        )
        if still is not None:
            return still
        moving = self.frame_ring.latest()
        return moving if moving is not None and moving.arrived_ms > taken_after_ms else None

    def _views_while_speaking(self, asr: AsrEvent, *, end_lag_ms: int) -> list[WorldSnapshot]:
        now_ms = self.clock_ms()
        if asr.speech_started_ago_ms is None:
            # Typed text, or a recogniser that does not say: about now
            return self.frame_ring.between(now_ms - 2000, now_ms)
        start_ms = now_ms - asr.speech_started_ago_ms - 300
        end_ms = now_ms - (asr.speech_ended_ago_ms or 0) - end_lag_ms
        return self.frame_ring.between(start_ms, max(end_ms, start_ms + 600))

    async def handle_asr(self, asr: AsrEvent) -> VisionFeedback | None:
        """Look once for a finished sentence, at the frame that shows best what it was about."""
        self._last_active_mono = time.monotonic()
        cal = self.calibration_store.current
        newest = self._current_view()
        frame_now_ms = newest.frame.device_ts_ms if newest is not None else 0
        self.attention.update_asr(asr.model_copy(update={"ts_ms": frame_now_ms}))
        if not self.trigger_policy.evaluate_asr(asr, thresholds=cal.semantic_trigger).should_run:
            return None

        view, speaker = newest, None
        if newest is not None:
            views = self._views_while_speaking(asr, end_lag_ms=cal.semantic_trigger.speech_end_lag_ms)
            speaker_id = who_was_speaking(views)
            view = choose_view(views, speaker_id) or newest
            if speaker_id is not None:
                speaker = view.find_person(speaker_id)
                self.attention.mark_speaker(
                    speaker_id, now_ms=frame_now_ms, hold_ms=cal.attention.speaker_post_dwell_ms
                )
        return await self._answer(view, asr.text.strip(), source="asr", asr=asr, speaker=speaker)

    async def handle_directive(self, directive: VisionDirective) -> dict[str, Any]:
        self._last_active_mono = time.monotonic()
        if directive.action in ("remember_face", "forget_face", "list_faces"):
            result = await self._handle_face_directive(directive)
            return {"request_id": directive.request_id, "action": directive.action, **result}
        cal = self.calibration_store.current
        asked_ms = self.clock_ms()
        newest = self._current_view()
        if newest is not None:
            directive = directive.model_copy(update={"ts_ms": newest.frame.device_ts_ms})
        self.attention.apply_directive(directive, calibration=cal)
        result: dict[str, Any] = {"ok": True, "request_id": directive.request_id, "action": directive.action}
        if directive.action != "ask_vision":
            if newest is not None:
                attention = self.attention.step(newest, calibration=cal, detect_events=False)
                self._last_attention = attention
                result["gaze_target"] = attention.command.without_positions().model_dump()
                await self._broadcast_gaze(newest, attention, "directive")
            return result

        feedback = await self._answer(
            choose_view(self.frame_ring.between(asked_ms - 500, asked_ms)) or newest,
            directive.question or "",
            source="directive",
            directive=directive,
            taken_after_ms=asked_ms if directive.fresh_frame else None,
        )
        if feedback is None:
            result.update(ok=False, error="superseded")
        else:
            result.update(ok=feedback.status == "ok", feedback=feedback.model_dump())
            if feedback.error is not None:
                result["error"] = feedback.error
        return result

    async def _handle_face_directive(self, directive: VisionDirective) -> dict[str, Any]:
        tenant = self.profile.tenant_id
        if directive.action == "list_faces":
            return {"ok": True, "people": self.faces.people(tenant)}
        name = clean_name(directive.target_name)
        if name is None:
            return {"ok": False, "error": "invalid_name"}
        if directive.action == "remember_face":
            return await self._remember_face(name, directive.target_person_id)
        if not await asyncio.to_thread(self.faces.forget, tenant, name):
            return {"ok": False, "error": "not_known", "name": name}
        return {"ok": True, "name": name}

    def _drop_texts_about_the_forgotten(self) -> None:
        """Somebody was forgotten, maybe at another robot: what was said and seen before may name them."""
        times_forgotten = self.faces.times_forgotten(self.profile.tenant_id)
        if times_forgotten != self._times_forgotten:
            self._times_forgotten = times_forgotten
            self._exchanges.clear()
            self._last_feedback = self._last_attention = None

    async def _remember_face(self, name: str, person_id: str | None) -> dict[str, Any]:
        """Learn the face of ``person_id``, or of whoever the robot is talking with, from the next frames."""
        if self._enrollment is not None:
            return {"ok": False, "error": "busy"}
        view = self._current_view()
        if view is None:
            return {"ok": False, "error": "no_frame"}
        person = view.find_person(person_id or view.attention.command.target_person_id or "")
        if person is None:
            return {"ok": False, "error": "no_person"}
        if person.name is not None and person.identity_state == "identified":
            return {"ok": False, "error": "already_known", "name": person.name}

        self._enrollment = enrollment = learning.Enrollment(person.person_id)
        try:
            await asyncio.wait_for(enrollment.complete.wait(), learning.TIME_LIMIT_S)
        except TimeoutError:
            pass  # there may be enough views all the same
        finally:
            self._enrollment = None
        if len(enrollment.views) < learning.ENOUGH_VIEWS:
            return {"ok": False, "error": "face_not_clear"}

        tenant, thresholds = self.profile.tenant_id, self.calibration_store.current.identity
        known, score, margin = self.faces.match(tenant, enrollment.average())
        if score >= thresholds.face_similarity_threshold and margin >= thresholds.face_min_margin:
            return {"ok": False, "error": "already_known", "name": known}
        if self.faces.knows(tenant, name):
            return {"ok": False, "error": "name_taken", "name": name}  # a different face has it
        stored = await asyncio.to_thread(self.faces.remember, tenant, name, enrollment.views)
        newest = self.frame_ring.latest()
        self.fusion.name_person(
            person.person_id, name, newest.frame.device_ts_ms if newest is not None else 0, thresholds
        )
        return {"ok": True, "person_id": person.person_id, **stored}

    def cancel_background_tasks(self) -> None:
        """Cancel any in-flight background stereo/semantic tasks safely from any thread."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        tasks: list[asyncio.Task[Any] | None] = [self._stereo_inflight, self._semantic_inflight, self._looks.take()]
        self._stereo_inflight = self._semantic_inflight = None
        for task in tasks:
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
        self._drop_texts_about_the_forgotten()
        gaze = self._last_attention.command.without_positions().model_dump() if self._last_attention else None
        return {
            "robot_id": self.robot_id,
            "tenant_id": self.profile.tenant_id,
            "mic_mount": self.profile.mic_mount,
            "frames_processed": self._frames_processed,
            "face_reid_runs": self._face_reid_runs,
            "face_reid_skips": self._face_reid_skips,
            "frame_ring": self.frame_ring.stats(),
            "gaze_target": gaze,
            "latest_feedback": self._last_feedback.model_dump() if self._last_feedback else None,
            "people_count": len(snap.people) if snap else 0,
        }
