"""Cloud HTTP/WebSocket Gateway for V3 multi-robot visual perception and management."""

from vision_v3.gateway.auth import check_http_auth, check_ws_auth, resolve_expected_token
from vision_v3.gateway.http_api import create_app
from vision_v3.gateway.ws_protocol import (
    handle_brain_websocket,
    handle_robot_websocket,
    pack_ws_binary_frame,
    unpack_ws_binary_frame,
)

__all__ = [
    "check_http_auth",
    "check_ws_auth",
    "create_app",
    "handle_brain_websocket",
    "handle_robot_websocket",
    "pack_ws_binary_frame",
    "resolve_expected_token",
    "unpack_ws_binary_frame",
]
