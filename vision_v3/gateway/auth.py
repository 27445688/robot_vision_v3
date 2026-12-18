"""Optional unified Bearer / API-Key authentication for HTTP & WebSocket Gateway endpoints.

When ``ServiceConfig.auth_token_env`` is unset or the referenced environment variable is empty,
authentication is disabled so local development and existing tests remain zero-config.
When set to a non-empty token, all ``/api/v3/*`` HTTP routes and ``/ws/v3/*`` WebSocket channels
require a constant-time matching token via:
  - HTTP: ``Authorization: Bearer <token>`` or ``X-API-Key: <token>``
  - WebSocket: ``Authorization: Bearer <token>``, ``X-API-Key: <token>``, or ``?token=<token>``
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Mapping
from typing import Any


def resolve_expected_token(auth_token_env: str | None) -> str | None:
    """Read expected API token from the configured environment variable (None = auth disabled)."""
    if not auth_token_env:
        return None
    env_name = auth_token_env.strip()
    if not env_name:
        return None
    val = os.environ.get(env_name, "").strip()
    return val or None


def extract_token_from_headers(headers: Mapping[str, str] | None) -> str | None:
    """Extract Bearer or X-API-Key token from case-insensitive HTTP/WS headers."""
    if not headers:
        return None
    auth_val: str | None = None
    api_key_val: str | None = None
    for k, v in headers.items():
        kl = str(k).lower()
        if kl == "authorization":
            auth_val = str(v).strip()
        elif kl == "x-api-key":
            api_key_val = str(v).strip()
    if auth_val:
        parts = auth_val.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            tok = parts[1].strip()
            if tok:
                return tok
    if api_key_val:
        return api_key_val
    return None


def extract_ws_token(websocket: Any) -> str | None:
    """Extract token from WebSocket headers first, then ``?token=...`` query param fallback."""
    headers = getattr(websocket, "headers", None)
    tok = extract_token_from_headers(headers)
    if tok:
        return tok
    qparams = getattr(websocket, "query_params", None)
    if qparams is not None:
        raw = qparams.get("token")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def is_token_authorized(presented: str | None, expected: str | None) -> bool:
    """Constant-time token verification (returns True when ``expected`` is None)."""
    if expected is None:
        return True
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def check_http_auth(headers: Mapping[str, str] | None, auth_token_env: str | None) -> bool:
    expected = resolve_expected_token(auth_token_env)
    if expected is None:
        return True
    return is_token_authorized(extract_token_from_headers(headers), expected)


def check_ws_auth(websocket: Any, auth_token_env: str | None) -> bool:
    expected = resolve_expected_token(auth_token_env)
    if expected is None:
        return True
    return is_token_authorized(extract_ws_token(websocket), expected)
