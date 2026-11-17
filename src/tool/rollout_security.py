"""Canonical filesystem boundaries for request-supplied rollout and media paths."""

from __future__ import annotations

import os
from pathlib import Path


class RolloutPathError(ValueError):
    """A rollout/media path cannot be safely consumed."""


def local_rollout_path(path: str | Path, *, kind: str = "directory") -> Path:
    configured = [
        item for item in os.environ.get("ROLLOUT_READ_ROOTS", "").split(os.pathsep) if item
    ]
    if any(not os.path.isabs(os.path.expanduser(item)) for item in configured):
        raise RolloutPathError("ROLLOUT_READ_ROOTS must contain absolute directories")
    roots = [
        os.path.realpath(os.path.expanduser(item))
        for item in configured
    ]
    if not roots:
        raise RolloutPathError("Configure ROLLOUT_READ_ROOTS before reading local rollouts or media")
    if not isinstance(path, (str, Path)) or not str(path).strip() or "\0" in str(path):
        raise RolloutPathError("Rollout/media paths must be nonempty local paths")
    if "://" in str(path):
        raise RolloutPathError("Rollout/media paths must be local paths")
    candidate = os.path.abspath(os.path.expanduser(path))
    for root in roots:
        prefix = root.rstrip(os.sep) + os.sep
        if candidate == root or candidate.startswith(prefix):
            resolved = os.path.realpath(candidate)
            for resolved_root in roots:
                resolved_prefix = resolved_root.rstrip(os.sep) + os.sep
                if resolved == resolved_root or resolved.startswith(resolved_prefix):
                    result = Path(resolved)
                    if kind == "directory" and result.is_dir():
                        return result
                    if kind == "file" and result.is_file():
                        return result
                    if kind == "entry" and (result.is_dir() or result.is_file()):
                        return result
                    raise RolloutPathError("Rollout/media path must be an existing permitted " + kind)
    raise RolloutPathError("Rollout/media path is outside ROLLOUT_READ_ROOTS")


def rollout_tree(path: str | Path) -> Path:
    """Check every descendant before recursive discovery, reading or copying."""
    root = local_rollout_path(path)
    pending = [root]
    visited: set[Path] = set()
    while pending:
        directory = pending.pop()
        if directory in visited:
            continue
        visited.add(directory)
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    child = local_rollout_path(entry.path, kind="entry")
                    if child.is_dir():
                        pending.append(child)
        except OSError as exc:
            raise RolloutPathError("Rollout directory tree cannot be read") from exc
    return root


def rollout_paths(paths: list[str] | None) -> list[str]:
    if paths is None:
        return []
    if not isinstance(paths, list):
        raise RolloutPathError("Trajectory paths must be provided as a list")
    return [str(rollout_tree(path)) for path in paths]


def rollout_path_error_response():
    import json
    from flask import Response

    return Response(
        json.dumps({
            "status": "error",
            "message": "Rollout/media paths must exist inside configured ROLLOUT_READ_ROOTS",
        }),
        status=400,
        mimetype="application/json",
    )
