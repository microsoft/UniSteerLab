"""Shared access control and filesystem boundaries for checkpoint management."""

from __future__ import annotations

import hmac
from functools import wraps
import os
from pathlib import Path
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote, urlparse


def checkpoint_management(handler):
    @wraps(handler)
    def authorized(*args, **kwargs):
        from flask import jsonify, request
        from loguru import logger

        error = checkpoint_authorization_error(request.headers.get("Authorization", ""))
        if error is not None:
            status, message = error
            logger.warning("Checkpoint management rejected: {}", message)
            return jsonify(status="error", message=message), status
        return handler(*args, **kwargs)

    return authorized


def checkpoint_tag(tag: str) -> str:
    if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", tag):
        raise ValueError("Checkpoint tag must be a single filename component")
    return tag


def local_checkpoint_path(
    path: str | Path, *, root: str | Path | None = None, write: bool = False
) -> Path:
    roots = [Path(root).expanduser().resolve()] if root is not None else []
    if not write:
        roots.extend(
            Path(item).expanduser().resolve()
            for item in os.environ.get("CHECKPOINT_READ_ROOTS", "").split(os.pathsep)
            if item
        )
    if not roots:
        raise ValueError("Configure CHECKPOINT_READ_ROOTS before local checkpoint reloads")
    candidate = os.path.abspath(os.path.join(roots[0], path))
    for allowed in roots:
        prefix = str(allowed).rstrip(os.sep) + os.sep
        if candidate != str(allowed) and candidate.startswith(prefix):
            resolved = os.path.realpath(candidate)
            for resolved_root in roots:
                resolved_prefix = str(resolved_root).rstrip(os.sep) + os.sep
                if resolved != str(resolved_root) and resolved.startswith(resolved_prefix):
                    result = Path(resolved)
                    if not write and not result.is_file():
                        raise ValueError("Checkpoint must be an existing file in a permitted directory")
                    return result
    raise ValueError("Checkpoint path is outside the permitted directories")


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
