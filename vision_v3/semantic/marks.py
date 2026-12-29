"""Ported & upgraded v2 Set-of-Mark (SoM) numbered boxes + local privacy name binding.

Names from the local/tenant gallery never have to leave the trusted boundary when
calling external/fallback VLMs: people are marked with ``[1]``, ``[2]`` boxes on a
frame copy, and ``bind_names`` deterministically replaces ``【1】`` with ``（name）``, or with
where the person is if nobody knows them. The numbers themselves mean nothing outside one call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from vision_v3.core.types import Box, Person3D

MARK_BGR = (255, 0, 255)
SENTENCE_ENDS = "。！？；!?"
_TAG = re.compile(
    r"[【\[〔［]\s*(?:P)?(\d{1,2})\s*[】\]〕］]|(?<![A-Za-z0-9_])P(\d{1,2})(?![A-Za-z0-9_])"
)
_MARKUP = re.compile(r"[*#`]+")
_BULLET = re.compile(r"^\s*(?:[-•·]|\d+[.、)）])\s*")
# What stands before a tag decides which words replace it for somebody nobody knows by name:
# "穿黑衣服的姑娘【1】", also "P1【1】": the person has been named already
_PERSON_NOUN = re.compile(
    r"(?:[人子士性生者孩童友年女男员客娘伙姨叔伯爷奶妈爸哥姐弟妹婆公嫂婶舅姑太师亲侣妻夫妇民众娃们他她]"
    r"|人物|[身背人]影|[同伙玩]伴|宝宝|用户|同事|家长|对方|主播|模特|P\d{1,2})$"
)
# "左边【1】": a clause that has only given the place so far
_PLACE_ONLY = re.compile(
    r"(?:^|[，。；：、！？\s])(?:画面|镜头)?(?:[最偏靠]?[左右中前后远近旁](?:[边侧方间央处面排]|[上下]?角)){1,2}$"
)
_CLAUSE_START = frozenset("，。；：、！？,.;:!? \n（(【[】]")
_CONNECTORS = frozenset("和与跟及同对向朝给把被让由从比看着到见是有为了在近而")  # "看着【1】": the tag is the object
# "可见人【1】和人【2】": a bare 人 says nothing once the number is gone, but "有人【1】" and "坐着的人【1】" do
_BARE_PERSON = re.compile(
    r"(?:^|(?<=[" + re.escape("".join(sorted(_CLAUSE_START | (_CONNECTORS - {"有", "了"})))) + r"]))"
    r"人(?=\s*[【\[〔［]\s*P?(\d{1,2})\s*[】\]〕］])"
)
# "两个人【1】【2】": one noun for several tags
_TAG_GROUP = re.compile(r"(?<=[人们])(?:[【\[〔［]\s*P?\d{1,2}\s*[】\]〕］][、和与及]?){2,}(?<![、和与及])")


@dataclass(frozen=True, slots=True)
class Mark:
    number: int
    person_id: str
    name: str | None
    box: Box
    side: str
    distance_m: float | None = None
    place: str = ""  # "左边的人", or "左边第二个人" when several people are on that side

    @property
    def label(self) -> str:
        """How text refers to this person: by name, else by where they are."""
        return self.name or self.place or f"{self.side.removeprefix('画面')}的人"


def _side_label(box: Box, width: int) -> str:
    ratio = box.center[0] / max(1, width)
    if ratio < 1.0 / 3.0:
        return "画面左边"
    if ratio < 2.0 / 3.0:
        return "画面中间"
    return "画面右边"


def choose_marks(
    people: list[Person3D],
    width: int,
    height: int,
    *,
    limit: int = 6,
    only_identified: bool = False,
) -> list[Mark]:
    """Select up to ``limit`` closest/largest people and number them left-to-right."""
    candidates: list[tuple[Person3D, Box]] = []
    for person in people:
        if only_identified and (not person.name or person.identity_state != "identified"):
            continue
        box = person.body_box or (person.face.box if person.face else None)
        if box is None:
            continue
        clipped = box.clipped(width, height)
        if clipped.is_valid():
            candidates.append((person, clipped))
    # Prioritize closer people (3D metric depth), falling back to 2D area
    candidates.sort(
        key=lambda item: (
            item[0].distance_m if item[0].distance_m is not None else 99.0,
            -item[1].area,
        )
    )
    selected = candidates[: max(0, limit)]
    selected.sort(key=lambda item: item[1].center[0])
    sides = [_side_label(box, width) for _p, box in selected]
    places = [
        f"{side.removeprefix('画面')}第{'一二三四五六七八九十'[sides[:i].count(side)]}个人"
        if sides.count(side) > 1 and sides[:i].count(side) < 10
        else ""
        for i, side in enumerate(sides)
    ]
    return [
        Mark(
            number=idx,
            person_id=p.person_id,
            name=p.name if p.identity_state == "identified" else None,
            box=box,
            side=sides[idx - 1],
            distance_m=p.distance_m,
            place=places[idx - 1],
        )
        for idx, (p, box) in enumerate(selected, start=1)
    ]


def _draw_marks_pil(image_bgr: np.ndarray, marks: list[Mark]) -> np.ndarray:
    """Draw numbered Set-of-Mark boxes via Pillow (supports BGR, BGRA, and 2D grayscale)."""
    from PIL import Image, ImageDraw, ImageFont

    if image_bgr.ndim == 3 and image_bgr.shape[2] >= 3:
        rgb = image_bgr[:, :, :3][:, :, ::-1]
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 1:
        rgb = image_bgr[:, :, 0]
    else:
        rgb = image_bgr
    pil_img = Image.fromarray(np.ascontiguousarray(rgb)).convert("RGB")
    draw = ImageDraw.Draw(pil_img)
    width = pil_img.width
    thickness = max(2, round(width / 640))
    pad = thickness + 2
    font_size = max(14, round(width / 42))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # pragma: no cover - Pillow < 10.1 fallback
        font = ImageFont.load_default()
    mark_rgb = (MARK_BGR[2], MARK_BGR[1], MARK_BGR[0])
    for mark in marks:
        b = mark.box.to_int()
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        draw.rectangle([x1, y1, x2, y2], outline=mark_rgb, width=thickness)
        label = f"P{mark.number}"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = max(1, int(bbox[2] - bbox[0]))
        th = max(1, int(bbox[3] - bbox[1]))
        top = y1 - th - 2 * pad
        if top < 0:
            top = y1
        draw.rectangle([x1, top, x1 + tw + 2 * pad, top + th + 2 * pad], fill=mark_rgb)
        draw.text((x1 + pad - bbox[0], top + pad - bbox[1]), label, fill=(255, 255, 255), font=font)
    return np.asarray(pil_img, dtype=np.uint8)[:, :, ::-1].copy()


def draw_marks(image_bgr: np.ndarray, marks: list[Mark]) -> np.ndarray:
    """Draw numbered Set-of-Mark boxes onto a copy of ``image_bgr`` (cv2 with PIL fallback)."""
    if not marks:
        return image_bgr
    try:
        import cv2
    except ImportError:
        return _draw_marks_pil(image_bgr, marks)
    if image_bgr.ndim == 2:
        canvas = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 1:
        canvas = cv2.cvtColor(image_bgr[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        canvas = image_bgr.copy()
    width = canvas.shape[1]
    thickness = max(2, round(width / 640))
    scale = max(0.5, width / 1800)
    pad = thickness + 2
    for mark in marks:
        b = mark.box.to_int()
        x1, y1 = b["x1"], b["y1"]
        cv2.rectangle(canvas, (x1, y1), (b["x2"], b["y2"]), MARK_BGR, thickness)
        label = f"P{mark.number}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = y1 - th - 2 * pad
        if top < 0:
            top = y1
        cv2.rectangle(canvas, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), MARK_BGR, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + pad, top + th + pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def _refer_to(mark: Mark, before: str, *, understood: bool) -> str:
    """The words for a person that go with the text ``before``; ``understood`` if the subject may be omitted."""
    if _PERSON_NOUN.search(before):
        return ""
    if before.endswith("的"):
        return "人"
    if _PLACE_ONLY.search(before):
        return mark.label.removeprefix(mark.side.removeprefix("画面"))
    if not before or before[-1] in _CLAUSE_START:
        return "" if understood else mark.label
    return mark.label if before[-1] in _CONNECTORS else f"（{mark.label}）"


def bind_names(text: str, marks: list[Mark]) -> tuple[str, set[int]]:
    """Replace ``【1】`` / ``[P1]`` / bare ``P1`` tags with whom they stand for.

    The first mention of a known person becomes ``（name）``. Everybody else is referred to by where
    they are, unless the text has described them already. Hallucinated tags are dropped. Returns
    the text and the numbers of the names used.
    """
    by_number = {m.number: m for m in marks}
    mentioned: set[int] = set()

    def replace_group(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(0)) if int(n) in by_number]
        mentioned.update(numbers)
        if not any(by_number[n].name for n in numbers):
            return ""
        return f"（{'、'.join(by_number[n].label for n in numbers)}）"

    def replace(match: re.Match[str]) -> str:
        bracketed = match.group(1) is not None
        num = int(match.group(1) or match.group(2))
        mark = by_number.get(num)
        if mark is None:
            return "" if bracketed else match.group(0)
        first = num not in mentioned
        mentioned.add(num)
        if first and mark.name:
            return f"（{mark.name}）"
        # "【1】在看书，【1】也在笑" stays clear without a second subject while nobody else has come up
        understood = bracketed and not first and mentioned == {num}
        return _refer_to(mark, match.string[: match.start()], understood=understood)

    def without_bare_noun(match: re.Match[str]) -> str:
        mark = by_number.get(int(match.group(1)))
        return "" if mark is not None and not mark.name else match.group(0)

    bound = _BARE_PERSON.sub(without_bare_noun, text or "")
    bound = _TAG.sub(replace, _TAG_GROUP.sub(replace_group, bound))
    return bound, {num for num in mentioned if by_number[num].name}


def finish_text(text: str, max_chars: int = 320) -> str:
    """Clean markdown/bullets and trim cleanly at a sentence boundary."""
    lines = [_BULLET.sub("", _MARKUP.sub("", line)).strip() for line in (text or "").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    joined = "".join(line if line[-1] in SENTENCE_ENDS + "，,、：:" else line + "。" for line in lines[:-1])
    joined = " ".join((joined + lines[-1]).split()).strip("\"“”' ")
    if len(joined) <= max_chars:
        return joined
    head = joined[: max(0, max_chars)]
    end = max(head.rfind(mark) for mark in SENTENCE_ENDS)
    return head[: end + 1] if end >= 0 else head.rstrip("，,、；;：: ")
