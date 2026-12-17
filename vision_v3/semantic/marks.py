"""Ported & upgraded v2 Set-of-Mark (SoM) numbered boxes + local privacy name binding.

Names from the local/tenant gallery never have to leave the trusted boundary when
calling external/fallback VLMs: people are marked with ``[1]``, ``[2]`` boxes on a
frame copy, and ``bind_names`` deterministically replaces ``【1】`` with ``（name）``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from vision_v3.core.types import Box, Person3D

MARK_BGR = (255, 0, 255)
SENTENCE_ENDS = "。！？；!?"
_TAG = re.compile(r"[【\[〔［]\s*(?:P)?(\d{1,2})\s*[】\]〕］]")
_MARKUP = re.compile(r"[*#`]+")
_BULLET = re.compile(r"^\s*(?:[-•·]|\d+[.、)）])\s*")


@dataclass(frozen=True, slots=True)
class Mark:
    number: int
    person_id: str
    name: str | None
    box: Box
    side: str
    distance_m: float | None = None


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
    return [
        Mark(
            number=idx,
            person_id=p.person_id,
            name=p.name if p.identity_state == "identified" else None,
            box=box,
            side=_side_label(box, width),
            distance_m=p.distance_m,
        )
        for idx, (p, box) in enumerate(selected, start=1)
    ]


def draw_marks(image_bgr: np.ndarray, marks: list[Mark]) -> np.ndarray:
    """Draw numbered Set-of-Mark boxes onto a copy of ``image_bgr`` (cv2 with PIL fallback)."""
    if not marks:
        return image_bgr
    try:
        import cv2
    except ImportError:
        from PIL import Image, ImageDraw

        rgb = image_bgr[:, :, ::-1] if (image_bgr.ndim == 3 and image_bgr.shape[2] >= 3) else image_bgr
        pil_img = Image.fromarray(np.ascontiguousarray(rgb))
        draw = ImageDraw.Draw(pil_img)
        width = pil_img.width
        thickness = max(2, round(width / 640))
        mark_rgb = (MARK_BGR[2], MARK_BGR[1], MARK_BGR[0])
        for mark in marks:
            b = mark.box.to_int()
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
            draw.rectangle([x1, y1, x2, y2], outline=mark_rgb, width=thickness)
            label = f"P{mark.number}"
            tw, th = max(24, 9 * len(label)), 16
            top = max(0, y1 - th - 4)
            draw.rectangle([x1, top, x1 + tw + 8, top + th + 4], fill=mark_rgb)
            draw.text((x1 + 4, top + 2), label, fill=(255, 255, 255))
        return np.asarray(pil_img, dtype=np.uint8)[:, :, ::-1].copy()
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


def bind_names(text: str, marks: list[Mark]) -> tuple[str, set[int]]:
    """Replace ``【1】`` / ``[P1]`` tags with local names on first mention; drop unknown tags."""
    names = {m.number: m.name for m in marks if m.name}
    used: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if num in names and num not in used:
            used.add(num)
            return f"（{names[num]}）"
        return ""

    return _TAG.sub(replace, text or ""), used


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
