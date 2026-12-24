"""Single source of truth for V3 3-end (Embedded / Brain / Vision) wire contracts."""

from vision_v3.contracts.messages import (
    AsrEvent,
    DeciderAnswerPayload,
    EmbeddedTelemetry,
    GazeTargetCommand,
    PersonInFrame,
    PersonSummary3D,
    PixelBox,
    StereoFrameMeta,
    VisionDirective,
    VisionFeedback,
    export_json_schemas,
)

__all__ = [
    "AsrEvent",
    "DeciderAnswerPayload",
    "EmbeddedTelemetry",
    "GazeTargetCommand",
    "PersonInFrame",
    "PersonSummary3D",
    "PixelBox",
    "StereoFrameMeta",
    "VisionDirective",
    "VisionFeedback",
    "export_json_schemas",
]
