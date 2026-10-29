"""Shared access control for inference checkpoint reloads."""

from __future__ import annotations

import hmac
import os
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote, urlparse


def checkpoint_request_headers() -> dict[str, str]:
    token = os.environ.get("INFERENCE_ADMIN_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set INFERENCE_ADMIN_TOKEN on the inference server and its training clients")
    return {"Authorization": f"Bearer {token}"}


def checkpoint_authorization_error(authorization: str) -> tuple[int, str] | None:
    token = os.environ.get("INFERENCE_ADMIN_TOKEN", "").strip()
    if not token:
        return 503, "Checkpoint reload is disabled: INFERENCE_ADMIN_TOKEN is not configured"
    expected = f"Bearer {token}".encode("utf-8")
    if not hmac.compare_digest(str(authorization).encode("utf-8"), expected):
        return 401, "Checkpoint reload requires a valid bearer token"
    return None


def _decoded_path(path: str) -> str:
    for _ in range(4):
        decoded = unquote(path)
        if decoded == path:
            break
        path = decoded
    if "%" in path or "\\" in path or any(part in {".", ".."} for part in path.split("/")):
        raise ValueError("Checkpoint URL contains an unsupported path")
    return path


def validate_checkpoint_url(url: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.fragment
    ):
        raise ValueError("Remote checkpoints require an approved HTTPS URL")
    path = _decoded_path(parsed.path)
    prefixes = os.environ.get("INFERENCE_CHECKPOINT_URL_PREFIXES", "")
    for prefix in filter(None, (item.strip() for item in prefixes.split(","))):
        allowed = urlparse(prefix)
        allowed_path = _decoded_path(allowed.path).rstrip("/")
        if (
            allowed.scheme == "https"
            and allowed.hostname == parsed.hostname
            and allowed.port in (None, 443)
            and allowed.username is None
            and allowed.password is None
            and not allowed.query
            and not allowed.fragment
            and allowed_path
            and (path == allowed_path or path.startswith(allowed_path + "/"))
        ):
            return
    raise ValueError("Remote checkpoint URL is not in INFERENCE_CHECKPOINT_URL_PREFIXES")


def redact_download_output(text: str) -> str:
    text = re.sub(r"(https?://[^\s?<>\"']+)\?[^\s<>\"']*", r"\1?REDACTED", text)
    return re.sub(r"(?i)(\bsig=)[^&\s<>\"']+", r"\1REDACTED", text)


def inference_actor_payload(state: Mapping[str, Any]) -> dict[str, Any]:
    required = ("cfg", "state_dim", "noise_action_dim", "pixel_shape", "actor", "update_step")
    payload = {key: state[key] for key in required}
    for key in ("algorithm", "actor_distribution", "policy_id"):
        if key in state:
            payload[key] = state[key]
    return payload
