"""Lightweight stateful per-robot sessions decoupled from stateless GPU inference pools."""

from vision_v3.session.manager import SessionManager
from vision_v3.session.robot_session import FrameStepResult, RobotSession

__all__ = ["FrameStepResult", "RobotSession", "SessionManager"]
