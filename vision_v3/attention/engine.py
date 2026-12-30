"""Multi-person 6-state social attention engine (3D Vision + Embedded DOA + Lip + ASR).

Eliminates both naive "largest 2D face wins" and jerky frame-by-frame argmax switching:
  1. Aligns visual 3D azimuth with embedded DOA (supports mic_mount='base' or 'head').
  2. Breaks close-seated multi-person DOA ambiguity using RTMW 68-pt lip motion + facing + 3D distance.
  3. Runs a 6-state social FSM with hysteresis margins & polite post-speech dwell times, by priority:
       LOCKED_DIRECTIVE -> LOCKED_SPEAKER (speaking) -> WAVE_GREET -> LOCKED_SPEAKER (dwell)
       -> GLANCE_NEWCOMER -> AMBIENT_ENGAGED / IDLE
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vision_v3.config import HostCalibrationConfig, RobotProfile, StereoThresholds
from vision_v3.contracts.messages import (
    AsrEvent,
    EmbeddedTelemetry,
    GazeTargetCommand,
    PersonInFrame,
    VisionDirective,
)
from vision_v3.core.types import Person3D, WorldSnapshot
from vision_v3.semantic.marks import choose_marks


REACH_MARGIN = 1.2  # how far past the limit somebody has to be before they count as having come or gone
ARRIVAL_MS = 3000  # whoever has been in the picture for longer has not just come in ...
ARRIVAL_GROWTH = 1.25  # ... unless they have come closer, and take up this much more of its width and height
PASSING_MIN_HEIGHT_PX = 120.0


def angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


@dataclass(slots=True)
class _ActiveDirective:
    request_id: str
    target_name: str | None
    target_person_id: str | None
    expires_at_ms: int


@dataclass(slots=True)
class _InPicture:
    """Somebody who is to be seen, near or not."""

    since_ms: int
    last_ms: int
    in_reach: bool
    size_px: float  # when they appeared, or were last found to be out of reach


def _size_px(person: Person3D) -> float:
    return (person.body_box.width * person.body_box.height) ** 0.5 if person.body_box is not None else 0.0


@dataclass(slots=True)
class AttentionDecision:
    command: GazeTargetCommand
    target_person: Person3D | None
    active_speaker: Person3D | None
    scores: dict[str, float] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)


class MultiPersonAttentionEngine:
    """Stateful per-robot attention arbiter driving embedded gaze and brain context."""

    def __init__(self, robot_id: str, profile: RobotProfile) -> None:
        self.robot_id = robot_id
        self.profile = profile
        self._directive: _ActiveDirective | None = None
        self._current_target_id: str | None = None
        self._current_mode: str = "idle"
        self._speaker_id: str | None = None
        self._speaker_hold_until_ms: int = 0
        self._wave_target_id: str | None = None
        self._wave_until_ms: int = 0
        self._wave_return_id: str | None = None
        self._last_wave_by_person: dict[str, int] = {}
        self._glance_target_id: str | None = None
        self._glance_until_ms: int = 0
        self._glance_return_id: str | None = None
        self._last_glance_ms: int = 0
        self._challenger_id: str | None = None
        self._challenger_since_ms: int = 0
        self._in_picture: dict[str, _InPicture] = {}
        self._known_people: set[str] = set()
        self._person_last_seen_ms: dict[str, int] = {}
        self._pending_entry_streak: dict[str, int] = {}
        self._hand_raised_streak: dict[str, int] = {}
        self._hand_raised_active: set[str] = set()
        self._last_hand_raised_ms: dict[str, int] = {}
        self._passing_streak: dict[str, int] = {}
        self._passing_active: set[str] = set()
        self._last_passing_ms: dict[str, int] = {}
        self._last_speaker_reported: str | None = None
        self._latest_telemetry: EmbeddedTelemetry | None = None
        self._latest_asr: AsrEvent | None = None

    def update_telemetry(self, telemetry: EmbeddedTelemetry) -> None:
        self._latest_telemetry = telemetry

    def update_asr(self, asr: AsrEvent) -> None:
        self._latest_asr = asr

    def apply_directive(
        self,
        directive: VisionDirective,
        *,
        calibration: HostCalibrationConfig,
    ) -> None:
        if directive.action in ("release_gaze", "cancel_directive"):
            self._directive = None
            return
        if directive.action == "look_at":
            ttl = directive.ttl_ms or calibration.attention.directive_default_ttl_ms
            self._directive = _ActiveDirective(
                request_id=directive.request_id,
                target_name=directive.target_name,
                target_person_id=directive.target_person_id,
                expires_at_ms=directive.ts_ms + ttl,
            )

    def mark_speaker(self, person_id: str, *, now_ms: int, hold_ms: int) -> None:
        """Keep following whoever just said something, as after any other detected speech."""
        self._speaker_id = person_id
        self._speaker_hold_until_ms = now_ms + hold_ms

    def _person_azimuth_for_doa(self, person: Person3D) -> float | None:
        if self.profile.mic_mount == "head":
            if person.position_3d is not None:
                return person.position_3d.camera_azimuth_deg
            return person.body_azimuth_deg
        return person.body_azimuth_deg

    def _score_person(
        self,
        person: Person3D,
        *,
        now_ms: int,
        calibration: HostCalibrationConfig,
    ) -> tuple[float, float]:
        """Return (speaker_score, ambient_score) in [0, 1]."""
        st = calibration.stereo
        att = calibration.attention
        w = att.weights

        # Distance score: near-field engaged zone gets 1.0, decays smoothly to near_field_max_m
        dist = person.distance_m
        if dist is None:
            dist_score = 0.5
        elif dist <= st.engaged_zone_m:
            dist_score = 1.0
        elif dist >= st.near_field_max_m:
            dist_score = 0.05
        else:
            span = max(0.1, st.near_field_max_m - st.engaged_zone_m)
            dist_score = max(0.05, 1.0 - (dist - st.engaged_zone_m) / span)

        # Facing / eye-contact score
        if person.head_pose is not None:
            if person.head_pose.facing_robot:
                facing_score = 1.0
            else:
                facing_score = max(0.0, 1.0 - abs(person.head_pose.yaw_deg) / 75.0)
        else:
            facing_score = 0.45 if person.face is not None else 0.15

        # Visual lip activity score (crucial when two people sit inside the same DOA cone)
        lip_score = person.lip_activity.score if person.lip_activity is not None else 0.0

        # Embedded DOA alignment score
        doa_score = 0.0
        tel = self._latest_telemetry
        doa_fresh = (
            tel is not None
            and tel.doa_deg is not None
            and tel.vad_active
            and (now_ms - tel.device_ts_ms) <= att.doa_fresh_ms
        )
        if doa_fresh and tel is not None and tel.doa_deg is not None:
            p_az = self._person_azimuth_for_doa(person)
            if p_az is not None:
                delta = angle_diff_deg(p_az, tel.doa_deg)
                if delta <= att.doa_cone_deg:
                    doa_score = (1.0 - delta / att.doa_cone_deg) * max(0.25, tel.doa_confidence)

        # Voiceprint / ASR name match boost
        asr_boost = 0.0
        asr = self._latest_asr
        if asr is not None and (now_ms - asr.ts_ms) <= 4000:
            if (
                asr.speaker_name
                and person.name
                and person.identity_state == "identified"
                and asr.speaker_name.strip().lower() == person.name.strip().lower()
            ):
                asr_boost = 0.35

        weight_sum = max(1e-6, w.doa + w.lip + w.facing + w.distance)
        speaker_score = (
            w.doa * doa_score + w.lip * lip_score + w.facing * facing_score + w.distance * dist_score
        ) / weight_sum + asr_boost
        speaker_score = min(1.0, speaker_score)

        # Ambient engagement prioritizes near-field presence + eye contact + mild continuity
        continuity = 0.08 if person.person_id == self._current_target_id else 0.0
        ambient_score = min(1.0, 0.48 * dist_score + 0.44 * facing_score + continuity)
        return round(speaker_score, 4), round(ambient_score, 4)

    def _people_in_reach(
        self, visible: list[Person3D], st: StereoThresholds, *, now_ms: int, forget_ms: int
    ) -> list[Person3D]:
        """Who is near enough to talk with.

        Measured distances waver. Whoever is at the limit stays on the side they were on until they are
        clearly past it, instead of coming and going all the time.
        """
        known = {pid: s for pid, s in self._in_picture.items() if abs(now_ms - s.last_ms) <= forget_ms}
        for p in visible:
            state = known.get(p.person_id)
            limit = st.near_field_max_m
            if state is not None:
                limit *= REACH_MARGIN if state.in_reach else 1.0 / REACH_MARGIN
            in_reach = p.distance_m is None or st.near_field_min_m <= p.distance_m <= limit
            if state is None:
                # Whoever comes into view because the head turns has been there all along
                since_ms = now_ms if p.motion_state != "unknown" else now_ms - ARRIVAL_MS - 1
                known[p.person_id] = _InPicture(since_ms, now_ms, in_reach, _size_px(p))
                continue
            if state.in_reach and not in_reach:
                state.size_px = _size_px(p)
            state.in_reach, state.last_ms = in_reach, now_ms
        self._in_picture = known
        return [p for p in visible if known[p.person_id].in_reach]

    def _has_just_come(self, person: Person3D, now_ms: int) -> bool:
        """Not somebody who has been sitting there all along and only now measures as near."""
        state = self._in_picture[person.person_id]
        return now_ms - state.since_ms <= ARRIVAL_MS or _size_px(person) >= ARRIVAL_GROWTH * state.size_px

    def _glance(
        self,
        visible: list[Person3D],
        valid_people: list[Person3D],
        newcomers: list[Person3D],
        calibration: HostCalibrationConfig,
        *,
        now_ms: int,
    ) -> Person3D | None:
        """Whoever hurries past, until they stop or are gone, or for a moment a newcomer.

        Somebody right in front of the robot is not left alone for long: then it is a brief look, now and then.
        """
        att = calibration.attention

        def somebody_else_is_here(person_id: str) -> bool:
            others = [p.distance_m for p in valid_people if p.person_id != person_id]
            return any(z is None or z <= calibration.stereo.engaged_zone_m for z in others)

        if self._glance_target_id is not None:
            person = next((p for p in visible if p.person_id == self._glance_target_id), None)
            brief = somebody_else_is_here(self._glance_target_id)
            on_time = self._last_glance_ms <= now_ms <= self._glance_until_ms  # the camera's clock may be set back
            if not on_time or (person is None and brief):
                self._glance_target_id = None
                if self._glance_return_id is not None:  # back to whoever was followed before
                    self._current_target_id, self._glance_return_id = self._glance_return_id, None
            elif person is not None:
                if person.motion_state != "stationary" and not brief:
                    self._glance_until_ms = now_ms + att.newcomer_glance_ms
                return person

        may_look_away = (now_ms - self._last_glance_ms) >= att.newcomer_cooldown_ms
        person = max((p for p in visible if p.person_id in self._passing_active), key=_size_px, default=None)
        if person is not None and not may_look_away and somebody_else_is_here(person.person_id):
            person = None
        if person is None and may_look_away and self._current_target_id is not None:
            person = next((p for p in newcomers if p.person_id != self._current_target_id), None)
        if person is not None:
            if self._glance_target_id is None:
                self._glance_return_id = self._current_target_id
            self._glance_target_id = person.person_id
            self._glance_until_ms = now_ms + att.newcomer_glance_ms
            self._last_glance_ms = now_ms
        return person

    def _detect_events(
        self,
        visible: list[Person3D],
        valid_people: list[Person3D],
        active_speaker: Person3D | None,
        calibration: HostCalibrationConfig,
        *,
        now_ms: int,
        frame_height: int,
    ) -> tuple[list[str], list[Person3D]]:
        events: list[str] = []
        att = calibration.attention
        current_by_id = {p.person_id: p for p in valid_people}
        current_ids = set(current_by_id.keys())

        # Update last-seen timestamps for already-known people
        for pid in current_ids & self._known_people:
            self._person_last_seen_ms[pid] = now_ms

        # Confirm new entries: immediate for near-field / prominent people; multi-frame confirm for tiny far heads
        newcomers: list[Person3D] = []
        new_candidates = current_ids - self._known_people
        for pid in list(self._pending_entry_streak.keys()):
            if pid not in new_candidates:
                del self._pending_entry_streak[pid]
        for pid in sorted(new_candidates):
            p = current_by_id[pid]
            is_near = p.distance_m is not None and p.distance_m <= calibration.stereo.engaged_zone_m
            is_prominent = (
                p.body_box is not None
                and frame_height > 0
                and p.body_box.height >= frame_height * att.near_entry_min_box_height_ratio
            )
            needed = 1 if (is_near or is_prominent) else att.far_entry_confirm_frames
            streak = self._pending_entry_streak.get(pid, 0) + 1
            if streak >= needed:
                self._pending_entry_streak.pop(pid, None)
                self._known_people.add(pid)
                self._person_last_seen_ms[pid] = now_ms
                if not self._has_just_come(p, now_ms):
                    continue
                events.append(f"person_entered:{pid}")
                if p.distance_m is None or p.distance_m <= calibration.stereo.engaged_zone_m:
                    newcomers.append(p)
            else:
                self._pending_entry_streak[pid] = streak

        # Grace TTL before emitting person_left (eliminates 1-2 frame occlusion entered/left storms)
        departed: list[str] = []
        for pid in sorted(self._known_people - current_ids):
            last_seen = self._person_last_seen_ms.get(pid, now_ms)
            if now_ms < last_seen:
                self._person_last_seen_ms[pid] = now_ms
                continue
            if (now_ms - last_seen) >= att.person_left_grace_ms:
                departed.append(pid)
        for pid in departed:
            self._known_people.discard(pid)
            self._person_last_seen_ms.pop(pid, None)
            self._hand_raised_streak.pop(pid, None)
            self._hand_raised_active.discard(pid)
            self._passing_streak.pop(pid, None)
            self._passing_active.discard(pid)
            events.append(f"person_left:{pid}")

        # Rising-edge debounced hand_raised & person_passing + cooldown
        visible_ids = {p.person_id for p in visible}
        for pid in list(self._hand_raised_streak.keys()):
            if pid not in current_ids:
                self._hand_raised_streak.pop(pid, None)
                self._hand_raised_active.discard(pid)
        for pid in list(self._passing_streak.keys()):
            if pid not in visible_ids:
                self._passing_streak.pop(pid, None)
                self._passing_active.discard(pid)

        # Waving and hurrying past count at any distance, the rest only from people in reach
        for p in visible:
            in_reach = p.person_id in current_ids
            if p.is_waving:
                events.append(f"person_waving:{p.person_id}")
                self._hand_raised_streak[p.person_id] = 0
                self._hand_raised_active.discard(p.person_id)
            elif in_reach and "hand_raised" in p.gestures:
                streak = self._hand_raised_streak.get(p.person_id, 0) + 1
                self._hand_raised_streak[p.person_id] = streak
                if streak >= att.hand_raised_confirm_frames and p.person_id not in self._hand_raised_active:
                    self._hand_raised_active.add(p.person_id)
                    last_hr = self._last_hand_raised_ms.get(p.person_id, -10**9)
                    if (now_ms - last_hr) >= att.hand_raised_cooldown_ms:
                        self._last_hand_raised_ms[p.person_id] = now_ms
                        events.append(f"hand_raised:{p.person_id}")
            else:
                self._hand_raised_streak[p.person_id] = 0
                self._hand_raised_active.discard(p.person_id)

            if p.motion_state == "unknown":
                pass  # leaves everybody as they were until the head is still again
            elif p.motion_state in ("moving_left", "moving_right") and (
                p.body_box is None or p.body_box.height >= PASSING_MIN_HEIGHT_PX
            ):
                p_streak = self._passing_streak.get(p.person_id, 0) + 1
                self._passing_streak[p.person_id] = p_streak
                if p_streak >= att.passing_confirm_frames and p.person_id not in self._passing_active:
                    self._passing_active.add(p.person_id)
                    last_pass = self._last_passing_ms.get(p.person_id, -10**9)
                    if (now_ms - last_pass) >= att.passing_cooldown_ms:
                        self._last_passing_ms[p.person_id] = now_ms
                        events.append(f"person_passing:{p.person_id}:{p.motion_state}")
            else:
                self._passing_streak[p.person_id] = 0
                self._passing_active.discard(p.person_id)

            if in_reach and p.expression_changed:
                hint = (p.facial_cue.cue_hint if p.facial_cue else None) or "shift"
                events.append(f"expression_changed:{p.person_id}:{hint}")
            if in_reach and p.held_objects:
                events.append(f"object_presented:{p.person_id}:{p.held_objects[0]}")

        spk_id = active_speaker.person_id if active_speaker else None
        if spk_id is not None and spk_id != self._last_speaker_reported:
            events.append(f"speaker_changed:{spk_id}")
            self._last_speaker_reported = spk_id
        return events, newcomers

    def step(
        self,
        snapshot: WorldSnapshot,
        *,
        calibration: HostCalibrationConfig,
        ttl_ms: int = 500,
        detect_events: bool = True,
    ) -> AttentionDecision:
        """Decide whom to follow on this frame.

        Pass ``detect_events=False`` to re-evaluate a frame that was already stepped, e.g. for a
        directive: counting it twice would confirm or swallow events that need several frames.
        """
        now_ms = snapshot.frame.device_ts_ms
        st = calibration.stereo
        att = calibration.attention

        visible = [p for p in snapshot.people if p.liveness_ok]
        valid_people = self._people_in_reach(visible, st, now_ms=now_ms, forget_ms=att.person_left_grace_ms)

        # Check explicit ASR name-based directive ("看张三") if no explicit HTTP directive active
        if self._directive is not None and now_ms >= self._directive.expires_at_ms:
            self._directive = None

        speaker_scores: dict[str, float] = {}
        ambient_scores: dict[str, float] = {}
        for p in valid_people:
            s_score, a_score = self._score_person(p, now_ms=now_ms, calibration=calibration)
            speaker_scores[p.person_id] = s_score
            ambient_scores[p.person_id] = a_score

        # Identify active speaker if VAD or lip+ASR indicates active speech
        tel = self._latest_telemetry
        vad_fresh = bool(tel and tel.vad_active and (now_ms - tel.device_ts_ms) <= att.doa_fresh_ms)
        asr_fresh = bool(self._latest_asr and (now_ms - self._latest_asr.ts_ms) <= 1500)
        active_speaker: Person3D | None = None
        if valid_people and (vad_fresh or asr_fresh):
            best_p = max(valid_people, key=lambda p: speaker_scores[p.person_id])
            if speaker_scores[best_p.person_id] >= 0.42:
                active_speaker = best_p
                self._speaker_id = best_p.person_id
                self._speaker_hold_until_ms = now_ms + att.speaker_post_dwell_ms

        events: list[str] = []
        newcomers: list[Person3D] = []
        if detect_events:
            events, newcomers = self._detect_events(
                visible,
                valid_people,
                active_speaker,
                calibration,
                now_ms=now_ms,
                frame_height=snapshot.frame.height,
            )

        # --- 6-State Social Attention Arbitration ---
        chosen: Person3D | None = None
        mode: str = "idle"
        state: str = "idle"
        reason: str = "no_engaged_person"
        request_id: str | None = None

        # State 1: LOCKED_DIRECTIVE (highest priority)
        if self._directive is not None:
            mode = "directive"
            request_id = self._directive.request_id
            if self._directive.target_person_id:
                chosen = next((p for p in visible if p.person_id == self._directive.target_person_id), None)
            elif self._directive.target_name:
                target_lower = self._directive.target_name.strip().lower()
                chosen = next(
                    (
                        p
                        for p in visible
                        if p.name and p.identity_state == "identified" and p.name.strip().lower() == target_lower
                    ),
                    None,
                )
            if chosen is not None:
                state = "tracking"
                reason = "directive_locked"
            else:
                state = "waiting"
                reason = "directive_target_waiting"

        # State 2: LOCKED_SPEAKER (actively speaking right now takes priority over waving)
        if mode == "idle" and active_speaker is not None:
            chosen = active_speaker
            mode = "speaker"
            state = "tracking"
            reason = "active_speaker_doa_lip_locked"
            self._wave_target_id = None
            self._glance_target_id = None

        # State 3: WAVE_GREET (prioritize the specific waving person over silent dwell/newcomer/ambient!)
        if mode == "idle":
            wavers = [p for p in visible if p.is_waving]  # calling somebody over is meant for a distance
            fresh_wavers = [
                p
                for p in wavers
                if (now_ms - self._last_wave_by_person.get(p.person_id, -10**9)) >= att.wave_cooldown_ms
            ]
            if fresh_wavers:
                # Pick the clearest & closest waving person
                def _wave_rank(p: Person3D) -> tuple[float, float, float]:
                    wscore = p.wave_activity.score if p.wave_activity else 0.7
                    dist = p.distance_m if p.distance_m is not None else 2.5
                    return (1.0 if p.facing_robot else 0.0, wscore, -dist)

                best_waver = max(fresh_wavers, key=_wave_rank)
                self._wave_return_id = self._current_target_id
                self._wave_target_id = best_waver.person_id
                self._wave_until_ms = now_ms + att.wave_greet_dwell_ms
                self._last_wave_by_person[best_waver.person_id] = now_ms
                self._glance_target_id = None
                chosen = best_waver
                mode = "wave"
                state = "tracking"
                reason = "wave_greet_priority"
            elif self._wave_target_id is not None and now_ms <= self._wave_until_ms:
                held_waver = next((p for p in visible if p.person_id == self._wave_target_id), None)
                if held_waver is not None:
                    chosen = held_waver
                    mode = "wave"
                    state = "tracking"
                    reason = "wave_greet_dwell"
                else:
                    self._wave_target_id = None
            elif self._wave_target_id is not None and now_ms > self._wave_until_ms:
                self._wave_target_id = None
                if self._wave_return_id is not None:
                    self._current_target_id = self._wave_return_id
                    self._wave_return_id = None

        # State 4: LOCKED_SPEAKER post-speech silent dwell (when nobody is waving)
        if mode == "idle" and self._speaker_id is not None and now_ms <= self._speaker_hold_until_ms:
            held = next((p for p in valid_people if p.person_id == self._speaker_id), None)
            if held is not None:
                chosen = held
                mode = "speaker"
                state = "tracking"
                reason = "speaker_post_speech_dwell"
                self._glance_target_id = None

        # State 5: GLANCE (at whoever hurries past for as long as they do, and briefly at newcomers)
        if mode == "idle":
            chosen = self._glance(visible, valid_people, newcomers, calibration, now_ms=now_ms)
            if chosen is not None:
                mode = "glance"
                state = "tracking"
                reason = "glance_at_passer_or_newcomer"

        # State 6: AMBIENT_ENGAGED (hysteresis margin + dwell time prevents jerky switching)
        if mode == "idle" and valid_people and self._glance_target_id is None:
            best_ambient = max(valid_people, key=lambda p: ambient_scores[p.person_id])
            current_obj = next((p for p in valid_people if p.person_id == self._current_target_id), None)
            if current_obj is None:
                chosen = best_ambient
                self._challenger_id = None
                reason = "ambient_initial_lock"
            elif best_ambient.person_id == current_obj.person_id:
                chosen = current_obj
                self._challenger_id = None
                reason = "ambient_retained"
            else:
                margin = ambient_scores[best_ambient.person_id] - ambient_scores[current_obj.person_id]
                if margin >= att.ambient_switch_margin:
                    if self._challenger_id != best_ambient.person_id:
                        self._challenger_id = best_ambient.person_id
                        self._challenger_since_ms = now_ms
                        chosen = current_obj
                        reason = "ambient_switch_confirming"
                    elif (now_ms - self._challenger_since_ms) >= att.ambient_switch_dwell_ms:
                        chosen = best_ambient
                        self._challenger_id = None
                        reason = "ambient_switched_after_dwell"
                    else:
                        chosen = current_obj
                        reason = "ambient_switch_confirming"
                else:
                    self._challenger_id = None
                    chosen = current_obj
                    reason = "ambient_hysteresis_hold"
            mode = "ambient"
            state = "tracking"

        if chosen is not None:
            self._current_target_id = chosen.person_id
            self._current_mode = mode
        elif mode == "idle":
            self._current_target_id = None
            self._current_mode = "idle"

        labels = {m.person_id: m.label for m in choose_marks(snapshot.people, snapshot.frame.width, snapshot.frame.height)}
        cmd = GazeTargetCommand(
            robot_id=self.robot_id,
            frame_id=snapshot.frame.frame_id,
            ts_ms=now_ms,
            expires_at_ms=now_ms + ttl_ms,
            mode=mode,  # type: ignore[arg-type]
            state=state,  # type: ignore[arg-type]
            target_person_id=chosen.person_id if chosen else None,
            target_name=chosen.name if (chosen and chosen.identity_state == "identified") else None,
            frame_width=snapshot.frame.width,
            frame_height=snapshot.frame.height,
            face_box=snapshot.pixel_box(chosen.face_box) if chosen else None,
            body_box=snapshot.pixel_box(chosen.body_box) if chosen else None,
            distance_m=round(chosen.distance_m, 3) if (chosen and chosen.distance_m is not None) else None,
            people=[
                PersonInFrame(
                    person_id=p.person_id,
                    name=p.name if p.identity_state == "identified" else None,
                    label=labels.get(p.person_id),
                    identity_state=p.identity_state,  # type: ignore[arg-type]
                    face_box=snapshot.pixel_box(p.face_box),
                    body_box=snapshot.pixel_box(p.body_box),
                    distance_m=round(p.distance_m, 3) if p.distance_m is not None else None,
                    facing_robot=p.facing_robot,
                    lip_speaking=p.lip_speaking,
                    is_waving=p.is_waving,
                    held_objects=list(p.held_objects),
                    liveness_ok=p.liveness_ok,
                )
                for p in snapshot.people
            ],
            confidence=(
                round(speaker_scores.get(chosen.person_id, chosen.confidence), 3)
                if chosen
                else 0.0
            ),
            reason=reason,
            request_id=request_id,
        )
        return AttentionDecision(
            command=cmd,
            target_person=chosen,
            active_speaker=active_speaker,
            scores=speaker_scores if (vad_fresh or asr_fresh) else ambient_scores,
            events=events,
        )
