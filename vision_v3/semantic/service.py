"""Unified Semantic Service: ONE VLM replaces EmotiEff + MiniCPM 1+N crops + Cloud Intent."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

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
# Told only to stay silent about small talk, it still spoke for the robot in 20 of 44 looks that needed no
# picture ("你是真人假人啊？" -> "我是桌面机器人"), and the brain took that for something seen; so, in 7 of 44.
_ANSWER_THE_USER = (
    "semantic_answer 的要求：你只是眼睛，不是机器人本人。用户这句话要看画面才能答，或者说的就是画面里看得见的东西，才用一句画面事实填写；"
    "问机器人自己（会不会、怕不怕、喜不喜欢、怎么知道、说过什么）、问气味声音冷热、闲聊、玩笑、倾诉，一律填空字符串。"
    "不要用“我”，不要复述用户的话，不要陪聊。"
)
_ANSWER_THE_BRAIN = "semantic_answer 的要求：直接回答大脑的提问，不能为空；看不到就说看不到。"
_TELL_THE_CHANGE = "semantic_answer 的要求：没有人提问，用一句话说明刚发生的变化，不能为空。"
_NOTHING_TO_SAY = "semantic_answer 的要求：没有人提问，也没有新变化，填空字符串。"
_SAY_IF_SO = "semantic_answer 的要求：没有人提问。是就用一句话写出来；不是或看不清楚，就填空字符串。"
# What the fast layer suspects goes to the model as a question. Told "P1 smiles" instead, the model
# reported a smile on a stern face; asked, it says no.
_IS_IT_SO = {
    "smile": "{tag}现在是不是在笑？",
    "brow_shift": "{tag}现在是不是皱眉或挑眉？",
    "object_presented": "{tag}手里是不是拿着东西？",
}
_COMPARE_FACES = (  # somebody may always look stern, and a slight smile shows only in comparison
    "第二张图是{tag}平时的脸，第三张图是{tag}现在的脸，{tag}的表情和情绪只看这两张图的差别："
    "嘴角比平时上扬就是 happy，眉头比平时皱是 confused 或 annoyed，瞪眼张嘴是 surprised，"
    "差别轻微就写 subtle，没有差别才是 neutral。"
)
_LOOK_AT_FACE = "第二张图是{tag}的脸部放大图，{tag}的表情和情绪以它为准。"


def face_closeup(frame_bgr: np.ndarray, person: Person3D | None) -> np.ndarray | None:
    """The head from the full camera picture. In the picture the model gets, the face is only some 55 pixels wide."""
    if person is None or person.face_box is None or not _has_clear_face_for_emotion(person):
        return None
    b = person.face_box
    x1, x2 = round(b.x1 - 0.25 * b.width), round(b.x2 + 0.25 * b.width)
    y1, y2 = round(b.y1 - 0.35 * b.height), round(b.y2 + 0.15 * b.height)
    closeup = frame_bgr[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    return closeup if min(closeup.shape[:2]) >= 24 else None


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
        closeup_of: str | None = None,
        with_usual_face: bool = False,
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
                desc_parts.append(f"P{m.number}({m.side},{dist},{facing}{face_vis}{motion}{waving})")
            lines.append("画面人物编号：" + "；".join(desc_parts))
        if closeup_of in mark_by_pid:
            tag = f"P{mark_by_pid[closeup_of].number}"
            lines.append((_COMPARE_FACES if with_usual_face else _LOOK_AT_FACE).format(tag=tag))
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
        news: list[str] = []
        questions: list[str] = []
        if events:
            for ev in events[:4]:
                parts = ev.split(":")
                kind = parts[0]
                pid = parts[1] if len(parts) >= 2 else ""
                mk = mark_by_pid.get(pid)
                tag = f"P{mk.number}" if mk else pid
                if kind == "person_entered" and tag:
                    news.append(f"{tag}刚进入画面")
                elif kind == "person_left" and tag:
                    news.append(f"{tag}离开画面")
                elif kind == "person_passing" and tag:
                    direction = "向左" if (len(parts) >= 3 and parts[2] == "moving_left") else "向右"
                    news.append(f"{tag}正{direction}快速走过")
                elif kind == "person_waving" and tag:
                    news.append(f"{tag}正在挥手打招呼")
                elif kind == "hand_raised" and tag:
                    news.append(f"{tag}举手")
                elif kind in ("expression_changed", "object_presented") and tag:
                    question = _IS_IT_SO.get(parts[2] if kind == "expression_changed" else kind)
                    if question is not None:
                        questions.append(question.format(tag=tag))
                else:
                    news.append(ev)
            if news:
                lines.append("刚刚发生的画面变化事件：" + "，".join(news))
        if asr and asr.text.strip():
            lines.append(_ANSWER_THE_USER)
        elif directive and directive.question:
            lines.append(_ANSWER_THE_BRAIN)
        elif questions:
            # With "请仔细看图回答" instead, a slight smile went unnoticed although both faces were there
            lines.append(("请对比平时的脸回答：" if with_usual_face else "请仔细看图回答：") + "".join(questions))
            lines.append(_TELL_THE_CHANGE if news else _SAY_IF_SO)
        else:
            lines.append(_TELL_THE_CHANGE if news else _NOTHING_TO_SAY)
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

        partner = active_speaker or (snapshot.find_person(gaze_id) if gaze_id else None)
        events = [] if trigger == "heartbeat" else attention.events  # what goes on for a while is no news
        face_of = partner
        if background := asr is None and directive is None:
            changed = next((event.split(":")[1] for event in events if event.startswith("expression_changed:")), "")
            face_of = snapshot.find_person(changed) or partner
        closeup = face_closeup(snapshot.frame.left_bgr, face_of)
        usual_face = face_of.usual_face if background and face_of is not None and closeup is not None else None
        marked_image = draw_marks(snapshot.frame.left_bgr, marks) if self.config.privacy_mask_names else snapshot.frame.left_bgr
        user_prompt = self._build_user_prompt(
            snapshot,
            marks,
            asr=asr,
            directive=directive,
            active_speaker=active_speaker,
            events=events,
            previous=previous,
            closeup_of=face_of.person_id if face_of is not None and closeup is not None else None,
            with_usual_face=usual_face is not None,
        )
        try:
            resp = await self.client.analyze(
                marked_image,
                system_prompt=SYSTEM_PROMPT_V3,
                user_prompt=user_prompt,
                timeout_s=self.config.timeout_s,
                closeups_bgr=[picture for picture in (usual_face, closeup) if picture is not None],
            )
            vlm_ms = resp.latency_ms
            if resp.structured:
                raw_ans = str(resp.structured.get("semantic_answer") or "")
                raw_sum = str(resp.structured.get("scene_summary") or "")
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
