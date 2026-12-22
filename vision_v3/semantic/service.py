"""Unified Semantic Service: ONE VLM replaces EmotiEff + MiniCPM 1+N crops + Cloud Intent."""

from __future__ import annotations

import time
from typing import Any, Literal

from vision_v3.attention.engine import AttentionDecision
from vision_v3.config import HostCalibrationConfig, SemanticVlmConfig
from vision_v3.contracts.messages import (
    AsrEvent,
    PersonSummary3D,
    VisionDirective,
    VisionFeedback,
)
from vision_v3.core.types import Person3D, WorldSnapshot
from vision_v3.semantic.decider import (
    Decider,
    HybridSocialDecider,
    addressed_to_robot,
    deictic_target,
    visual_relevance,
)
from vision_v3.semantic.marks import Mark, bind_names, choose_marks, draw_marks, finish_text
from vision_v3.semantic.vlm_client import FakeVlmClient, OpenAICompatVlmClient, VlmClient

# Canonical 7-class social emotion taxonomy -> Chinese display labels
EMOTION_ZH: dict[str, str] = {
    "neutral": "平静",
    "happy": "开心",
    "curious": "好奇",
    "surprised": "惊讶",
    "sad": "难过",
    "confused": "困惑",
    "tired": "疲惫",
}


def emotion_to_zh(emotion: str | None) -> str:
    if not emotion:
        return "-"
    key = emotion.strip().lower()
    return EMOTION_ZH.get(key, emotion)


def _has_clear_face_for_emotion(person: Person3D | None) -> bool:
    """Return True only when a person's facial expression is genuinely observable."""
    if person is None:
        return False
    if person.is_waving:
        return True
    if person.head_pose is not None and abs(person.head_pose.yaw_deg) <= 45.0:
        if person.keypoints is None:
            return True
        f68 = person.keypoints.face68
        if f68.shape == (68, 3) and float(f68[36, 2]) >= 0.30 and float(f68[45, 2]) >= 0.30:
            inter_eye = float(((f68[45, 0] - f68[36, 0]) ** 2 + (f68[45, 1] - f68[36, 1]) ** 2) ** 0.5)
            if inter_eye >= 16.0:
                return True
    if person.face is not None and person.face.box.is_valid() and person.face.box.height >= 45.0:
        if person.head_pose is None or abs(person.head_pose.yaw_deg) <= 45.0:
            return True
    return False


# Fixed static system prompt maximizes KV-cache prefix reuse across all robots!
SYSTEM_PROMPT_V3 = (
    "你是桌面社交陪伴机器人的视觉语义与表情分析引擎。画面中人物可能带有紫色编号框 P1、P2 等。"
    "请严格输出单行紧凑 JSON 对象（不要换行、不要缩进、不要 Markdown 代码块），仅包含四个字段："
    "semantic_answer（30字内精准中文回答，回答用户提问、挥手、快速走过或表情变化；凡提及画面中带框人物，包括回答第一人称提问时，首次提及必须标注【数字】，如【1】）、"
    "scene_summary（25字内简洁中文场景与人物摘要，涉及带框人物同样标注【数字】）、"
    "emotion（当前主互动者情绪，仅限 happy/neutral/curious/surprised/sad/confused/tired 之一）、"
    "person_emotions（对象，键为画面全部人物编号如 P1、P2，值为对应情绪词）。"
    "情绪判断必须严格保守：只有正脸或半侧脸清晰可见且表情明确时才输出非 neutral 情绪；若人物远景模糊、侧身背对、被遮挡或看不清五官，一律输出 neutral，严禁猜测微笑或好奇。"
    "严禁编造画面中不可见的信息。"
)


def summarize_person(person: Person3D, *, is_gaze_target: bool) -> PersonSummary3D:
    return PersonSummary3D(
        person_id=person.person_id,
        name=person.name if person.identity_state == "identified" else None,
        identity_state=person.identity_state,  # type: ignore[arg-type]
        distance_m=None if person.distance_m is None else round(person.distance_m, 3),
        depth_source=person.depth_source,  # type: ignore[arg-type]
        azimuth_deg=person.body_azimuth_deg,
        elevation_deg=person.body_elevation_deg,
        facing_robot=person.facing_robot,
        lip_speaking=person.lip_speaking,
        is_waving=person.is_waving,
        liveness_ok=person.liveness_ok,
        expression_hint=person.facial_cue.cue_hint if person.facial_cue else None,
        gestures=list(person.gestures),
        held_objects=list(person.held_objects),
        is_gaze_target=is_gaze_target,
    )


class UnifiedSemanticService:
    """Single-call Set-of-Mark VLM + Bounded Decider producing VisionFeedback for Brain."""

    def __init__(
        self,
        config: SemanticVlmConfig | None = None,
        *,
        client: VlmClient | None = None,
        decider: Decider | None = None,
    ) -> None:
        self.config = config or SemanticVlmConfig(provider="fake")
        if client is not None:
            self.client = client
        elif self.config.provider == "fake":
            self.client = FakeVlmClient()
        else:
            self.client = OpenAICompatVlmClient(self.config)
        self.decider: Decider = decider or HybridSocialDecider()

    async def health_check(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Delegate readiness preflight to the underlying VLM client when supported."""
        hc = getattr(self.client, "health_check", None)
        if callable(hc):
            return await hc(timeout_s=timeout_s)
        return {
            "ok": True,
            "base_url": self.config.base_url,
            "model": self.config.model,
            "available_models": [self.config.model],
            "model_matched": True,
            "transport": "custom",
            "latency_ms": 0.0,
            "error": None,
        }

    async def aclose(self) -> None:
        """Close underlying VLM HTTP connection pools cleanly on shutdown."""
        closer = getattr(self.client, "aclose", None)
        if callable(closer):
            await closer()

    def _build_user_prompt(
        self,
        snapshot: WorldSnapshot,
        marks: list[Mark],
        *,
        asr: AsrEvent | None,
        directive: VisionDirective | None,
        active_speaker: Person3D | None,
        events: list[str],
    ) -> str:
        mark_by_pid = {m.person_id: m for m in marks}
        lines: list[str] = []
        if marks:
            desc_parts = []
            for m in marks:
                p = snapshot.find_person(m.person_id)
                if m.distance_m is not None:
                    prefix = "约" if (p and p.depth_source == "mono_prior") else ""
                    dist = f"{prefix}{m.distance_m:.2f}米"
                else:
                    dist = "未知距离"
                facing = "正看机器人" if (p and p.facing_robot) else "未正看"
                face_vis = "" if _has_clear_face_for_emotion(p) else "，面部看不清"
                motion = ""
                if p and p.motion_state == "moving_left":
                    motion = "，正在向左快速走动"
                elif p and p.motion_state == "moving_right":
                    motion = "，正在向右快速走动"
                waving = "，正在挥手打招呼" if (p and p.is_waving) else ""
                cue = f"，面部线索:{p.facial_cue.cue_hint}" if (p and p.facial_cue and p.facial_cue.cue_hint) else ""
                held = f"，手持:{','.join(p.held_objects)}" if (p and p.held_objects) else ""
                desc_parts.append(f"P{m.number}({m.side},{dist},{facing}{face_vis}{motion}{waving}{cue}{held})")
            lines.append("画面人物编号：" + "；".join(desc_parts))
        if active_speaker is not None:
            mk = mark_by_pid.get(active_speaker.person_id)
            tag = f"P{mk.number}" if mk else active_speaker.person_id
            lines.append(f"当前锁定的说话人：{tag}（由声源定位与唇动联合确认）")
        if directive and directive.question:
            lines.append(f"大脑定向提问：{directive.question}")
        if asr and asr.text.strip():
            lines.append(f"用户刚才说：{asr.text.strip()}")
        if events:
            readable_events: list[str] = []
            for ev in events[:4]:
                parts = ev.split(":")
                kind = parts[0]
                pid = parts[1] if len(parts) >= 2 else ""
                mk = mark_by_pid.get(pid)
                tag = f"P{mk.number}" if mk else pid
                if kind == "person_entered" and tag:
                    readable_events.append(f"{tag}刚进入画面")
                elif kind == "person_left" and tag:
                    readable_events.append(f"{tag}离开画面")
                elif kind == "person_passing" and tag:
                    direction = "向左" if (len(parts) >= 3 and parts[2] == "moving_left") else "向右"
                    readable_events.append(f"{tag}正{direction}快速走过")
                elif kind == "person_waving" and tag:
                    readable_events.append(f"{tag}正在挥手打招呼")
                elif kind == "hand_raised" and tag:
                    readable_events.append(f"{tag}举手")
                elif kind == "expression_changed" and tag:
                    hint = parts[2] if len(parts) >= 3 else "变化"
                    readable_events.append(f"{tag}表情变化({hint})")
                elif kind == "object_presented" and tag:
                    obj = parts[2] if len(parts) >= 3 else "物体"
                    readable_events.append(f"{tag}手持{obj}")
                else:
                    readable_events.append(ev)
            lines.append("刚刚发生的画面变化事件：" + "，".join(readable_events))
        lines.append("请输出单行紧凑 JSON。")
        return "\n".join(lines)

    async def analyze(
        self,
        snapshot: WorldSnapshot,
        attention: AttentionDecision,
        *,
        trigger: Literal["asr", "scene_change", "directive", "heartbeat"],
        calibration: HostCalibrationConfig,
        asr: AsrEvent | None = None,
        directive: VisionDirective | None = None,
    ) -> VisionFeedback:
        t0 = time.perf_counter()
        active_speaker = attention.active_speaker
        gaze_id = attention.command.target_person_id

        # Step 1: Run fast Bounded Decider (predicate + deictic choice) before heavy VLM
        deictic_options: list[str] = []
        for p in snapshot.people:
            for obj in p.held_objects:
                deictic_options.append(f"{p.person_id}:{obj}")
        for obj in snapshot.objects:
            if obj.label not in deictic_options:
                deictic_options.append(obj.label)

        questions = [addressed_to_robot(), visual_relevance()]
        if deictic_options and asr is not None:
            questions.append(deictic_target(deictic_options))
        answers = await self.decider.decide(
            questions,
            asr=asr,
            snapshot=snapshot,
            active_speaker=active_speaker,
        )
        ans_map = {a.name: a for a in answers}
        addressed_ans = ans_map.get("addressed_to_robot")
        deictic_ans = ans_map.get("deictic_target")
        relevance_ans = ans_map.get("visual_relevance")

        # Step 2: Single-call Set-of-Mark VLM (skip if pure non-visual ASR & low relevance)
        marks = choose_marks(
            snapshot.people,
            snapshot.frame.width,
            snapshot.frame.height,
            limit=self.config.max_marks,
            only_identified=False,
        )
        skip_vlm = (
            trigger == "asr"
            and relevance_ans is not None
            and (relevance_ans.probability or 0.0) < 0.25
            and not (directive and directive.action == "ask_vision")
        )
        semantic_answer = ""
        scene_summary = ""
        emotion: str | None = None
        person_emotions: dict[str, str] = {}
        vlm_ms = 0.0

        if not skip_vlm:
            marked_image = draw_marks(snapshot.frame.left_bgr, marks) if self.config.privacy_mask_names else snapshot.frame.left_bgr
            user_prompt = self._build_user_prompt(
                snapshot,
                marks,
                asr=asr,
                directive=directive,
                active_speaker=active_speaker,
                events=attention.events,
            )
            try:
                resp = await self.client.analyze(
                    marked_image,
                    system_prompt=SYSTEM_PROMPT_V3,
                    user_prompt=user_prompt,
                    timeout_s=self.config.timeout_s,
                )
                vlm_ms = resp.latency_ms
                if resp.structured:
                    raw_ans = str(resp.structured.get("semantic_answer") or "")
                    raw_sum = str(resp.structured.get("scene_summary") or "")
                    raw_emo = resp.structured.get("emotion")
                    emotion = str(raw_emo) if raw_emo else None
                    raw_pe = resp.structured.get("person_emotions")
                    if isinstance(raw_pe, dict):
                        mark_by_tag = {f"P{m.number}": m.person_id for m in marks}
                        mark_by_num = {str(m.number): m.person_id for m in marks}
                        for key, val in raw_pe.items():
                            if not val:
                                continue
                            k = str(key).strip()
                            pid = mark_by_tag.get(k) or mark_by_num.get(k)
                            if pid is not None:
                                emo_val = str(val).strip().lower()
                                if emo_val not in EMOTION_ZH:
                                    emo_val = "neutral"
                                p_obj = snapshot.find_person(pid)
                                if emo_val != "neutral" and not _has_clear_face_for_emotion(p_obj):
                                    emo_val = "neutral"
                                person_emotions[pid] = emo_val
                    if emotion is not None:
                        emo_top = emotion.strip().lower()
                        if emo_top not in EMOTION_ZH:
                            emo_top = "neutral"
                        # Prevent hallucinated top-level emotion when nobody in frame has an observable face
                        if (
                            emo_top != "neutral"
                            and asr is None
                            and not any(_has_clear_face_for_emotion(p) for p in snapshot.people)
                        ):
                            emo_top = "neutral"
                        emotion = emo_top
                else:
                    raw_ans = resp.text
                    raw_sum = ""
                bound_ans, _ = bind_names(raw_ans, marks)
                bound_sum, _ = bind_names(raw_sum, marks)
                semantic_answer = finish_text(bound_ans, max_chars=320)
                scene_summary = finish_text(bound_sum, max_chars=160)
            except Exception:
                # Graceful perception-only degradation (never blocks Brain!)
                scene_summary = _perception_fallback_summary(snapshot)
                semantic_answer = scene_summary
        else:
            scene_summary = _perception_fallback_summary(snapshot)

        people_summary = [
            summarize_person(p, is_gaze_target=(p.person_id == gaze_id)) for p in snapshot.people
        ]
        speaker_summary = (
            summarize_person(active_speaker, is_gaze_target=(active_speaker.person_id == gaze_id))
            if active_speaker is not None
            else None
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return VisionFeedback(
            robot_id=snapshot.robot_id,
            frame_id=snapshot.frame.frame_id,
            device_ts_ms=snapshot.frame.device_ts_ms,
            generated_ts_ms=int(time.time() * 1000),
            trigger=trigger,
            utterance_id=asr.utterance_id if asr else None,
            request_id=directive.request_id if directive else None,
            active_speaker=speaker_summary,
            addressed_to_robot=addressed_ans.to_payload() if addressed_ans else None,
            deictic_target=deictic_ans.to_payload() if deictic_ans else None,
            semantic_answer=semantic_answer,
            scene_summary=scene_summary,
            emotion=emotion,
            person_emotions=person_emotions,
            people=people_summary,
            events=list(attention.events),
            timings_ms={"semantic_total_ms": total_ms, "vlm_ms": vlm_ms},
        )


def _perception_fallback_summary(snapshot: WorldSnapshot) -> str:
    if not snapshot.people:
        return "当前画面中无人。"
    parts: list[str] = []
    for p in snapshot.people[:4]:
        who = p.name if (p.name and p.identity_state == "identified") else p.person_id
        dist = f"约{p.distance_m:.1f}米" if p.distance_m is not None else ""
        parts.append(f"{who}{dist}")
    return f"画面中有{len(snapshot.people)}人：" + "、".join(parts) + "。"
