"""Ported v2 protocol adapter so AnnieHarbor & legacy embedded work on Day 1.

Emits exact v2 wire payloads derived from V3's 3D WorldSnapshot + AttentionDecision + VisionFeedback:
  - ``vision.people``
  - ``vision.perception`` (kind=face, kind=gesture)
  - ``visualllm`` schema_version=2 (with strict <= 1100-byte AnnieHarbor facts validation!)
"""

from __future__ import annotations

import json
from typing import Any

from vision_v3.attention.engine import AttentionDecision
from vision_v3.config import CompatV2Config
from vision_v3.contracts.messages import VisionFeedback
from vision_v3.core.types import Box, Person3D, WorldSnapshot

FACTS_LIMIT = 1100
SUBJECT_KEYS = {"id", "kind", "attributes", "action", "position", "confidence"}
IDENTITY_KEY = "identity"


def _encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def validate_v2_facts(value: Any, *, allow_identity: bool = False) -> bool:
    """Mirrors AnnieHarbor ``room_monitor._visual_facts`` validation byte-for-byte."""
    if not isinstance(value, dict) or not value:
        return False
    if not set(value) <= {"subjects", "relations", "uncertainties", "changes"}:
        return False
    subjects = value.get("subjects", [])
    if not isinstance(subjects, list) or len(subjects) > 12:
        return False
    allowed = SUBJECT_KEYS | ({IDENTITY_KEY} if allow_identity else set())
    for item in subjects:
        if (
            not isinstance(item, dict)
            or not set(item) <= allowed
            or any(not isinstance(item.get(k), str) for k in ("id", "kind"))
            or not item["id"].strip()
            or not item["kind"].strip()
        ):
            return False
        if any(k in item and not isinstance(item[k], str) for k in ("action", "position")):
            return False
        if "attributes" in item and (
            not isinstance(item["attributes"], list)
            or len(item["attributes"]) > 8
            or any(not isinstance(a, str) for a in item["attributes"])
        ):
            return False
        if "confidence" in item and (
            type(item["confidence"]) not in (float, int) or not 0 <= item["confidence"] <= 1
        ):
            return False
    for name in ("relations", "uncertainties", "changes"):
        items = value.get(name, [])
        if not isinstance(items, list) or len(items) > 16:
            return False
        if name == "relations":
            if any(
                not isinstance(item, dict)
                or set(item) != {"subject", "relation", "object"}
                or any(not isinstance(v, str) for v in item.values())
                for item in items
            ):
                return False
        elif any(not isinstance(item, str) for item in items):
            return False
    return len(_encode(value)) <= FACTS_LIMIT


def fit_v2_facts_budget(facts: dict[str, Any], *, allow_identity: bool = False) -> dict[str, Any]:
    facts = json.loads(_encode(facts))
    while not validate_v2_facts(facts, allow_identity=allow_identity):
        subjects = facts.get("subjects", [])
        objects = [s for s in subjects if s.get("kind") != "person"]
        if facts.get("changes"):
            facts["changes"].pop()
        elif objects:
            subjects.remove(objects[-1])
        elif any("action" in s and len(s["action"]) > 12 for s in subjects):
            for s in subjects:
                if "action" in s:
                    s["action"] = s["action"][:12]
        elif len(subjects) > 1:
            subjects.pop()
        else:
            return {"subjects": [], "relations": [], "uncertainties": [], "changes": []}
    return facts


def _area_ratio(box: Box, width: int, height: int) -> float | None:
    clipped = box.clipped(width, height)
    area = clipped.int_area()
    return round(area / max(1, width * height), 6) if area > 0 else None


def _position_text(person: Person3D, width: int) -> str:
    box = person.body_box or (person.face.box if person.face else None)
    if box is None:
        side = "画面中间"
    else:
        ratio = box.center[0] / max(1, width)
        side = "画面左侧" if ratio < 1 / 3 else ("画面中间" if ratio < 2 / 3 else "画面右侧")
    if person.distance_m is not None:
        if person.distance_m <= 1.2:
            return side + "近处"
        if person.distance_m >= 2.4:
            return side + "远处"
    return side


class LegacyV2CompatAdapter:
    """Projects V3 internal state into v2 Room payloads during progressive migration."""

    def __init__(self, config: CompatV2Config | None = None) -> None:
        self.config = config or CompatV2Config()

    def vision_people(self, snapshot: WorldSnapshot, attention: AttentionDecision) -> dict[str, Any]:
        w, h = snapshot.frame.width, snapshot.frame.height
        cmd = attention.command
        people_payload = []
        for p in snapshot.people:
            fbox = p.face_box.clipped(w, h) if p.face_box else None
            people_payload.append(
                {
                    "subject_id": p.person_id,
                    "track_id": p.body_track_id,
                    "bbox": p.body_box.clipped(w, h).to_int() if p.body_box else None,
                    "face_bbox": fbox.to_int() if fbox else None,
                    "face_area_ratio": _area_ratio(fbox, w, h) if fbox else None,
                    "name": p.name if p.identity_state == "identified" else None,
                    "identity_state": p.identity_state,
                    "identity_confidence": p.identity_confidence,
                    "confidence": round(p.confidence, 4),
                }
            )
        return {
            "type": "vision.people",
            "version": 1,
            "camera_id": snapshot.robot_id,
            "frame_id": snapshot.frame.frame_id,
            "timestamp_ms": snapshot.frame.device_ts_ms,
            "expires_at_ms": snapshot.frame.device_ts_ms + self.config.people_ttl_ms,
            "frame_size": [w, h],
            "gaze": {
                "mode": cmd.mode,
                "state": cmd.state,
                "subject_id": cmd.target_person_id,
                "request_id": cmd.request_id,
            },
            "people": people_payload,
        }

    def legacy_face(
        self,
        snapshot: WorldSnapshot,
        attention: AttentionDecision,
        *,
        emotion: str | None = None,
    ) -> dict[str, Any]:
        w, h = snapshot.frame.width, snapshot.frame.height
        target = attention.target_person
        tracks = []
        if target is not None and target.face_box is not None:
            box = target.face_box.clipped(w, h)
            ratio = _area_ratio(box, w, h)
            if ratio is not None:
                tracks.append(
                    {
                        "name": target.name if target.identity_state == "identified" else None,
                        "bbox": box.to_int(),
                        "expression": emotion,
                        "area_ratio": ratio,
                    }
                )
        return {"type": "vision.perception", "kind": "face", "tracks": tracks}

    def legacy_gesture(self, snapshot: WorldSnapshot, attention: AttentionDecision) -> dict[str, Any]:
        target = attention.target_person or (snapshot.people[0] if snapshot.people else None)
        if target is not None and "single_finger" in target.gestures:
            return {
                "type": "vision.perception",
                "kind": "gesture",
                "gesture": {"state": "active", "active_finger_length_ratio": float(target.finger_length_ratio)},
            }
        return {
            "type": "vision.perception",
            "kind": "gesture",
            "gesture": {"state": "stop", "active_finger_length_ratio": 0.0},
        }

    def visualllm_v2(
        self,
        snapshot: WorldSnapshot,
        feedback: VisionFeedback,
    ) -> dict[str, Any]:
        w = snapshot.frame.width
        subjects: list[dict[str, Any]] = []
        relations: list[dict[str, str]] = []
        for p in snapshot.people[:12]:
            attrs: list[str] = []
            if p.facing_robot:
                attrs.append("面向机器人")
            if p.lip_speaking:
                attrs.append("正在说话")
            subj: dict[str, Any] = {
                "id": p.person_id,
                "kind": "person",
                "position": _position_text(p, w),
                "confidence": round(max(0.0, min(1.0, p.confidence)), 2),
            }
            if attrs:
                subj["attributes"] = attrs
            if self.config.allow_identity_in_facts and p.name and p.identity_state == "identified":
                subj[IDENTITY_KEY] = {"name": p.name, "state": "identified", "source": "face"}
            subjects.append(subj)
            for idx, obj_label in enumerate(p.held_objects):
                if len(subjects) < 12 and len(relations) < 16:
                    oid = f"{obj_label}_{idx + 1}"
                    subjects.append({"id": oid, "kind": obj_label, "position": f"{p.person_id}手中"})
                    relations.append({"subject": p.person_id, "relation": "holds", "object": oid})

        raw_facts = {
            "subjects": subjects,
            "relations": relations,
            "uncertainties": [],
            "changes": list(feedback.events)[:16],
        }
        facts = fit_v2_facts_budget(raw_facts, allow_identity=self.config.allow_identity_in_facts)
        description = (feedback.scene_summary or feedback.semantic_answer or "当前画面无明显变化。")[:800]
        return {
            "type": "visualllm",
            "schema_version": 2,
            "description": description,
            "timestamp": snapshot.frame.device_ts_ms,
            "facts": facts,
            "frame_id": snapshot.frame.frame_id,
        }
