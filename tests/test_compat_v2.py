"""Tests for LegacyV2CompatAdapter mirroring AnnieHarbor's 1100-byte facts rules."""

from __future__ import annotations

import numpy as np

from vision_v3.attention.engine import MultiPersonAttentionEngine
from vision_v3.compat.v2_adapter import FACTS_LIMIT, LegacyV2CompatAdapter, fit_v2_facts_budget, validate_v2_facts
from vision_v3.config import CompatV2Config, HostCalibrationConfig, RobotProfile
from vision_v3.contracts.messages import VisionFeedback
from vision_v3.core.types import Box, FaceObservation, Person3D, StereoFrame, Vec3, WorldSnapshot


def test_v2_facts_budget_trimming_strictly_matches_annieharbor() -> None:
    huge = {
        "subjects": [
            {
                "id": f"person_{i}",
                "kind": "person",
                "position": "画面中间近处",
                "action": "非常详细且超过十二个字符的长动作描述测试内容",
                "confidence": 0.92,
            }
            for i in range(12)
        ],
        "relations": [],
        "uncertainties": [],
        "changes": [f"person_{i}进入画面触发事件" for i in range(16)],
    }
    assert validate_v2_facts(huge) is False
    fitted = fit_v2_facts_budget(huge)
    assert validate_v2_facts(fitted) is True
    assert len(str(fitted)) > 0


def test_legacy_v2_adapter_emits_people_face_gesture_and_visualllm() -> None:
    p = Person3D(
        person_id="person_1",
        body_track_id=1,
        body_box=Box(120, 40, 360, 460),
        confidence=0.95,
        face=FaceObservation(Box(190, 60, 290, 170), 0.94),
        face_box=Box(190, 60, 290, 170),
        position_3d=Vec3(0.0, 0.0, 0.95),
        body_azimuth_deg=0.0,
        gestures=["single_finger"],
        finger_length_ratio=0.18,
        held_objects=["cup"],
        name="张三",
        identity_state="identified",
        identity_confidence=0.9,
    )
    snap = WorldSnapshot("robot_a", StereoFrame("robot_a", 7, 1000, 1005, np.zeros((480, 640, 3), dtype=np.uint8)), people=[p])
    att = MultiPersonAttentionEngine("robot_a", RobotProfile()).step(snap, calibration=HostCalibrationConfig())
    fb = VisionFeedback(
        robot_id="robot_a",
        frame_id=7,
        device_ts_ms=1000,
        generated_ts_ms=1080,
        trigger="asr",
        semantic_answer="（张三）正拿着杯子微笑。",
        emotion="happy",
        events=["person_entered:person_1"],
    )

    adapter = LegacyV2CompatAdapter(CompatV2Config(enabled=True, allow_identity_in_facts=False))
    v_people = adapter.vision_people(snap, att)
    v_face = adapter.legacy_face(snap, att, emotion="happy")
    v_gest = adapter.legacy_gesture(snap, att)
    v_llm = adapter.visualllm_v2(snap, fb)

    assert v_people["type"] == "vision.people" and len(v_people["people"]) == 1
    assert v_face["kind"] == "face" and v_face["tracks"][0]["name"] == "张三" and v_face["tracks"][0]["expression"] == "happy"
    assert v_gest["gesture"]["state"] == "active"
    assert v_llm["type"] == "visualllm" and v_llm["schema_version"] == 2
    assert validate_v2_facts(v_llm["facts"], allow_identity=False) is True
    assert FACTS_LIMIT == 1100
