"""Unified Semantic Service: ONE VLM replaces EmotiEff + MiniCPM 1+N crops + Cloud Intent."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from vision_v3.config import HostCalibrationConfig, SemanticVlmConfig
from vision_v3.contracts.messages import (
    AsrEvent,
    PersonSummary3D,
    VisionDirective,
    VisionFeedback,
)
from vision_v3.core.types import Person3D, WorldSnapshot
from vision_v3.perception.monocular import MAX_DISTANCE_M
from vision_v3.semantic.annoyance import AnnoyanceCheck
from vision_v3.semantic.decider import Decider, HybridSocialDecider, addressed_to_robot, deictic_target
from vision_v3.semantic.marks import Mark, bind_names, choose_marks, draw_marks, finish_text
from vision_v3.semantic.vlm_client import FakeVlmClient, OpenAICompatVlmClient, VlmClient

if TYPE_CHECKING:  # the attention engine uses this package for its labels
    from vision_v3.attention.engine import AttentionDecision

# The emotions and intensities the brain can react to -> Chinese display labels
EMOTION_ZH: dict[str, str] = {
    "neutral": "平静",
    "happy": "开心",
    "curious": "好奇",
    "surprised": "惊讶",
    "focused": "专注",
    "sad": "难过",
    "confused": "困惑",
    "tired": "疲惫",
    "annoyed": "烦躁",
}
INTENSITY_ZH: dict[str, str] = {"subtle": "细微", "moderate": "明显", "strong": "强烈"}


def emotion_to_zh(emotion: str | None, intensity: str | None = None) -> str:
    if not emotion:
        return "-"
    label = EMOTION_ZH.get(emotion.strip().lower(), emotion)
    return f"{label}·{INTENSITY_ZH[intensity]}" if intensity in INTENSITY_ZH else label


def read_emotion(written: Any) -> tuple[str | None, str | None]:
    """The emotion and the intensity in what the model wrote about one person, e.g. "happy strong"."""
    words = re.findall(r"[a-z]+", str(written).lower())
    return (
        next((word for word in words if word in EMOTION_ZH), None),
        next((word for word in words if word in INTENSITY_ZH), None),
    )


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


@dataclass(frozen=True, slots=True)
class Exchange:
    """What the user said last and what was seen then, so "那这个呢" still makes sense."""

    text: str
    answer: str
    seconds_ago: int


# Fixed static system prompt maximizes KV-cache prefix reuse across all robots!
SYSTEM_PROMPT_V3 = (
    "你是桌面社交陪伴机器人的视觉语义与表情分析引擎。你写下看到的事实，由另一个对话模型用它自己的口吻说出来。"
    "画面中人物可能带有紫色编号框 P1、P2 等，编号框是后加的标注，不要描述它。"
    "请严格输出单行紧凑 JSON 对象（不要换行、不要缩进、不要 Markdown 代码块），仅包含四个字段："
    "semantic_answer（30字内精准中文，按用户消息里“semantic_answer 的要求”填写）、"
    "scene_summary（60到100字中文画面描述：每个人的位置、衣着、动作和手里的东西，再写主要物品和环境，用第三人称，不判断心情）、"
    "emotion（当前主互动者的情绪词）、"
    "person_emotions（对象，键为画面全部人物编号如 P1、P2，值为“情绪词 强度”，用空格隔开，neutral 不写强度）。"
    "以上两段文字写到带框人物时，先写位置或外貌，再紧跟【数字】，例如“左边穿黑衣服的人【1】”。"
    f"情绪词仅限 {'/'.join(EMOTION_ZH)} 之一。"
    "强度仅限 subtle（细看才看得出）/moderate（清楚看得出）/strong（一眼就看得出）之一。"
    "情绪判断必须严格保守：只有正脸或半侧脸清晰可见且表情明确时才输出非 neutral 情绪；若人物远景模糊、侧身背对、被遮挡或看不清五官，一律输出 neutral，严禁猜测微笑或好奇。"
    "只有 focused 看动作不看脸：盯着屏幕、书本或手机做事就用它，侧脸、低头、专心时皱眉都算，看着镜头不算。"
    "annoyed 只用于明显的不耐烦或生气，拿不准就用 neutral。"
    "只写看得见的，看不清就写看不清，严禁编造画面中不可见的信息。"
)


# What belongs into semantic_answer depends on why V3 looks. The code knows that, so every look gets
# the one instruction that applies. Given all of them as conditions, the model mixed the cases up.
_ANSWER_THE_USER = "semantic_answer 的要求：只有需要看画面才能回答时，才用画面事实回答用户刚才说的话；闲聊、问候、倾诉情绪或与画面无关时填空字符串，不要陪聊。"
_ANSWER_THE_BRAIN = "semantic_answer 的要求：直接回答大脑的提问，不能为空；看不到就说看不到。"
_TELL_THE_CHANGE = "semantic_answer 的要求：没有人提问，用一句话说明刚发生的变化，不能为空。"
_NOTHING_TO_SAY = "semantic_answer 的要求：没有人提问，也没有新变化，填空字符串。"


def summarize_person(person: Person3D, *, is_gaze_target: bool, label: str | None = None) -> PersonSummary3D:
    return PersonSummary3D(
        person_id=person.person_id,
        name=person.name if person.identity_state == "identified" else None,
        label=label,
        identity_state=person.identity_state,  # type: ignore[arg-type]
        distance_m=None if person.distance_m is None else round(person.distance_m, 3),
        depth_source=person.depth_source,  # type: ignore[arg-type]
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
        self._background_running = 0

    @property
    def background_full(self) -> bool:
        """True when background looks of all robots together already use their share of the model.

        The rest stays free, so a question never queues behind somebody else's refresh.
        """
        return self._background_running >= max(1, self.config.max_concurrency - 2)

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
        previous: Exchange | None = None,
    ) -> str:
        mark_by_pid = {m.person_id: m for m in marks}
        lines: list[str] = []
        if marks:
            desc_parts = []
            for m in marks:
                p = snapshot.find_person(m.person_id)
                dist = _how_far(p, digits=2) or "未知距离"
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
        if previous is not None:
            answer = f"，当时的回答是“{previous.answer}”" if previous.answer else ""
            lines.append(f"上一句（{previous.seconds_ago}秒前）用户说“{previous.text}”{answer}")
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
        if asr and asr.text.strip():
            lines.append(_ANSWER_THE_USER)
        elif directive and directive.question:
            lines.append(_ANSWER_THE_BRAIN)
        else:
            lines.append(_TELL_THE_CHANGE if events else _NOTHING_TO_SAY)
        lines.append("请输出单行紧凑 JSON。")
        return "\n".join(lines)

    @staticmethod
    def _read_emotions(
        structured: dict[str, Any],
        snapshot: WorldSnapshot,
        marks: list[Mark],
        partner: Person3D | None,
        annoyance: AnnoyanceCheck | None,
    ) -> tuple[tuple[str | None, str | None], dict[str, str]]:
        """The conversation partner's emotion with its intensity, and everybody's emotion."""

        def read(written: Any, person: Person3D | None) -> tuple[str, str | None]:
            emotion, intensity = read_emotion(written)
            if emotion is None or person is None:
                return "neutral", None
            if emotion == "focused" and person.facing_robot:
                emotion = "neutral"  # they are with the robot; the brain would lower its voice for them
            if emotion != "focused" and not _has_clear_face_for_emotion(person):
                return "neutral", None  # being busy shows in what somebody does, the rest only in the face
            taken_ms = snapshot.frame.device_ts_ms
            if annoyance is not None and not annoyance.may_report(person.person_id, emotion, taken_ms):
                return "neutral", None
            return emotion, None if emotion == "neutral" else intensity or "moderate"

        per_person: dict[str, tuple[str, str | None]] = {}
        raw = structured.get("person_emotions")
        if isinstance(raw, dict):
            by_number = {str(m.number): m.person_id for m in marks}
            for key, value in raw.items():
                person_id = by_number.get(str(key).strip().removeprefix("P"))
                if person_id is not None and value:
                    per_person[person_id] = read(value, snapshot.find_person(person_id))
        emotions = {person_id: emotion for person_id, (emotion, _intensity) in per_person.items()}
        if partner is not None and partner.person_id in per_person:
            return per_person[partner.person_id], emotions
        overall = structured.get("emotion")
        return (read(overall, partner) if overall else (None, None)), emotions

    async def analyze(
        self,
        snapshot: WorldSnapshot,
        attention: AttentionDecision,
        *,
        trigger: Literal["asr", "scene_change", "directive", "heartbeat"],
        calibration: HostCalibrationConfig,
        asr: AsrEvent | None = None,
        directive: VisionDirective | None = None,
        previous: Exchange | None = None,
        annoyance: AnnoyanceCheck | None = None,
    ) -> VisionFeedback:
        """Look at ``snapshot`` once and describe it. Never raises: a failed look says so.

        ``annoyance`` is what earlier looks of this robot saw; without it annoyance is reported at once.
        """
        background = asr is None and directive is None
        self._background_running += background
        try:
            return await self._analyze(
                snapshot,
                attention,
                trigger=trigger,
                asr=asr,
                directive=directive,
                previous=previous,
                annoyance=annoyance,
            )
        finally:
            self._background_running -= background

    async def _analyze(
        self,
        snapshot: WorldSnapshot,
        attention: AttentionDecision,
        *,
        trigger: Literal["asr", "scene_change", "directive", "heartbeat"],
        asr: AsrEvent | None,
        directive: VisionDirective | None,
        previous: Exchange | None,
        annoyance: AnnoyanceCheck | None,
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

        questions = [addressed_to_robot()]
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

        # Step 2: Single-call Set-of-Mark VLM
        marks = choose_marks(
            snapshot.people,
            snapshot.frame.width,
            snapshot.frame.height,
            limit=self.config.max_marks,
            only_identified=False,
        )
        labels = {m.person_id: m.label for m in marks}
        semantic_answer = ""
        scene_summary = ""
        emotion: str | None = None
        intensity: str | None = None
        person_emotions: dict[str, str] = {}
        vlm_ms = 0.0
        error: str | None = None

        marked_image = draw_marks(snapshot.frame.left_bgr, marks) if self.config.privacy_mask_names else snapshot.frame.left_bgr
        user_prompt = self._build_user_prompt(
            snapshot,
            marks,
            asr=asr,
            directive=directive,
            active_speaker=active_speaker,
            events=[] if trigger == "heartbeat" else attention.events,  # what goes on for a while is no news
            previous=previous,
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
                partner = active_speaker or (snapshot.find_person(gaze_id) if gaze_id else None)
                (emotion, intensity), person_emotions = self._read_emotions(
                    resp.structured, snapshot, marks, partner, annoyance
                )
            elif resp.text.lstrip().startswith("{"):
                raw_ans = raw_sum = ""
                error = "bad_output"  # JSON cut off at max_tokens; its fragments are not an answer
            else:
                raw_ans, raw_sum = resp.text, ""
            semantic_answer = finish_text(bind_names(raw_ans, marks)[0], max_chars=320)
            scene_summary = finish_text(bind_names(raw_sum, marks)[0], max_chars=320)
        except Exception as exc:
            error = "timeout" if "timeout" in type(exc).__name__.lower() else "model_error"
        if error is not None:
            # Still say who is there, but never pass it off as an answer
            scene_summary = _perception_fallback_summary(snapshot, labels)

        people_summary = [
            summarize_person(p, is_gaze_target=(p.person_id == gaze_id), label=labels.get(p.person_id))
            for p in snapshot.people
        ]
        speaker_summary = (
            summarize_person(
                active_speaker,
                is_gaze_target=(active_speaker.person_id == gaze_id),
                label=labels.get(active_speaker.person_id),
            )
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
            status="ok" if error is None else "failed",
            error=error,  # type: ignore[arg-type]
            utterance_id=asr.utterance_id if asr else None,
            request_id=directive.request_id if directive else None,
            active_speaker=speaker_summary,
            addressed_to_robot=addressed_ans.to_payload() if addressed_ans else None,
            deictic_target=deictic_ans.to_payload() if deictic_ans else None,
            semantic_answer=semantic_answer,
            scene_summary=scene_summary,
            emotion=emotion,
            emotion_intensity=intensity,  # type: ignore[arg-type]
            person_emotions=person_emotions,
            people=people_summary,
            events=list(attention.events),
            timings_ms={"semantic_total_ms": total_ms, "vlm_ms": vlm_ms},
        )


def _how_far(person: Person3D | None, *, digits: int) -> str:
    if person is None or person.distance_m is None:
        return ""
    if person.depth_source != "mono_prior":
        return f"{person.distance_m:.{digits}f}米"
    if person.distance_m >= MAX_DISTANCE_M - 0.05:
        return f"{MAX_DISTANCE_M:.0f}米以外"
    return f"约{person.distance_m:.{digits}f}米"


def _perception_fallback_summary(snapshot: WorldSnapshot, labels: dict[str, str]) -> str:
    if not snapshot.people:
        return "当前画面中无人。"
    parts: list[str] = []
    for p in snapshot.people[:4]:
        parts.append(f"{labels.get(p.person_id, '一个人')}{_how_far(p, digits=1)}")
    return f"画面中有{len(snapshot.people)}人：" + "、".join(parts) + "。"
