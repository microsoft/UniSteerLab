from __future__ import annotations

from typing import Any, Protocol

import torch


class ModelIOAdapter(Protocol):
    def preprocess_observation(self, env_obs: dict[str, Any]) -> dict[str, Any]: ...

    def postprocess_action(self, action: torch.Tensor) -> torch.Tensor: ...
