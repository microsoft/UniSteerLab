"""Restricted checkpoint serialization, including NumPy replay and RNG state."""

from __future__ import annotations

from collections import OrderedDict, deque
import io
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch


_TYPE = "__unisteerlab_checkpoint_type__"


def _encode(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        stream = io.BytesIO()
        np.save(stream, value, allow_pickle=False)
        return {_TYPE: "numpy_scalar" if isinstance(value, np.generic) else "numpy", "data": stream.getvalue()}
    if isinstance(value, deque):
        return {_TYPE: "deque", "items": [_encode(item) for item in value], "maxlen": value.maxlen}
    if isinstance(value, dict):
        if _TYPE in value:
            raise ValueError("Checkpoint contains a reserved serialization key")
        result = OrderedDict() if isinstance(value, OrderedDict) else {}
        result.update((key, _encode(item)) for key, item in value.items())
        if isinstance(value, OrderedDict) and hasattr(value, "_metadata"):
            result._metadata = _encode(value._metadata)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_encode(item) for item in value)
    if value is None or type(value) in (str, bytes, int, float, bool) or isinstance(value, torch.Tensor):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        kind = value.get(_TYPE)
        if kind in ("numpy", "numpy_scalar"):
            array = np.load(io.BytesIO(value["data"]), allow_pickle=False)
            return array[()] if kind == "numpy_scalar" else array
        if kind == "deque":
            return deque((_decode(item) for item in value["items"]), maxlen=value["maxlen"])
        if kind is not None:
            raise ValueError("Unsupported checkpoint serialization type")
        result = OrderedDict() if isinstance(value, OrderedDict) else {}
        result.update((key, _decode(item)) for key, item in value.items())
        if isinstance(value, OrderedDict) and hasattr(value, "_metadata"):
            result._metadata = _decode(value._metadata)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_decode(item) for item in value)
    return value


def save_checkpoint_state(state: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # Exclusive temporary files avoid following a pre-existing ".tmp" symlink.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(_encode(state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint_state(path: str | Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a state dictionary")
    return _decode(state)
