"""Unified VLM semantic layer: Set-of-Mark privacy binding, Bounded Decider, Thin VLM Client."""

from vision_v3.semantic.decider import (
    Answer,
    Decider,
    HybridSocialDecider,
    Question,
    addressed_to_robot,
    deictic_target,
    visual_relevance,
)
from vision_v3.semantic.marks import Mark, bind_names, choose_marks, draw_marks, finish_text
from vision_v3.semantic.service import UnifiedSemanticService
from vision_v3.semantic.trigger import SemanticTriggerDecision, SemanticTriggerPolicy
from vision_v3.semantic.vlm_client import FakeVlmClient, OpenAICompatVlmClient, VlmClient, VlmResponse

__all__ = [
    "Answer",
    "Decider",
    "FakeVlmClient",
    "HybridSocialDecider",
    "Mark",
    "OpenAICompatVlmClient",
    "Question",
    "SemanticTriggerDecision",
    "SemanticTriggerPolicy",
    "UnifiedSemanticService",
    "VlmClient",
    "VlmResponse",
    "addressed_to_robot",
    "bind_names",
    "choose_marks",
    "deictic_target",
    "draw_marks",
    "finish_text",
    "visual_relevance",
]
