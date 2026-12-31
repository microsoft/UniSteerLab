from __future__ import annotations

from typing import Any

from src.model.adapter_base import PolicyAdapterBase
from src.model.OpenPi.pi05_original import Pi05OriginalAdapter
from src.model.policy_config import resolve_policy_type


def build_policy_adapter(
    cfg: Any, *, dataset_statistics: dict[str, Any], device: str
) -> PolicyAdapterBase:
    policy_type = resolve_policy_type(cfg)
    if policy_type == "smolvla":
        from src.model.smolvla import SmolVLAAdapter

        adapter = SmolVLAAdapter
    elif policy_type == "pi0":
        from src.model.OpenPi.pi0_original import Pi0OriginalAdapter

        adapter = Pi0OriginalAdapter
    else:
        adapter = Pi05OriginalAdapter
    return adapter(cfg, dataset_statistics=dataset_statistics, device=device)
