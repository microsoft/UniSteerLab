from __future__ import annotations

import math
from typing import Any, Mapping


RECAP_VALUE_BACKEND = "recap_value"


def build_recap_reward_sequence(
    *,
    num_chunks: int,
    success: bool,
    progress_scale: float,
    max_chunks: int,
    discount: float,
) -> tuple[list[float], list[float]]:
    num_chunks = int(num_chunks)
    max_chunks = int(max_chunks)
    progress_scale = float(progress_scale)
    discount = float(discount)

    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")
    if max_chunks <= 0:
        raise ValueError(f"max_chunks must be positive, got {max_chunks}")
    if num_chunks > max_chunks:
        raise ValueError(
            f"ReCAP episode exceeds max_chunks: num_chunks={num_chunks}, max_chunks={max_chunks}"
        )
    if not math.isfinite(progress_scale) or not 0.0 <= progress_scale <= 1.0:
        raise ValueError(f"progress_scale must be finite and in [0, 1], got {progress_scale}")
    if not math.isfinite(discount) or not 0.0 <= discount <= 1.0:
        raise ValueError(f"discount must be finite and in [0, 1], got {discount}")

    if success:
        target_values = [
            -progress_scale * float(num_chunks - 1 - step_idx) / float(max_chunks)
            for step_idx in range(num_chunks)
        ]
    else:
        target_values = [-1.0] * num_chunks

    rewards = [
        target_values[step_idx] - discount * target_values[step_idx + 1]
        for step_idx in range(num_chunks - 1)
    ]
    rewards.append(target_values[-1])
    return [float(value) for value in target_values], [float(value) for value in rewards]


def validate_recap_reward_sidecar(
    *,
    summary: Mapping[str, Any],
    decision_scores: Mapping[str, Any],
    success: bool,
    num_chunks: int,
    atol: float = 1e-7,
) -> float:
    backend = str(summary.get("backend", ""))
    if backend != RECAP_VALUE_BACKEND:
        raise ValueError(f"Expected reward backend {RECAP_VALUE_BACKEND!r}, got {backend!r}")

    required_summary_keys = (
        "success",
        "num_noise_chunks",
        "progress_scale",
        "max_chunks",
        "discount",
        "terminal",
    )
    missing = [key for key in required_summary_keys if key not in summary]
    if missing:
        raise KeyError(f"Missing ReCAP summary fields: {missing}")
    if bool(summary["success"]) != bool(success):
        raise ValueError(
            f"ReCAP success mismatch: sidecar={bool(summary['success'])}, trajectory={bool(success)}"
        )
    if not bool(summary["terminal"]):
        raise ValueError("ReCAP sidecar must mark the final transition terminal")
    if int(summary["num_noise_chunks"]) != int(num_chunks):
        raise ValueError(
            "ReCAP chunk-count mismatch: "
            f"sidecar={int(summary['num_noise_chunks'])}, trajectory={int(num_chunks)}"
        )

    target_values = decision_scores.get("value_target")
    rewards = decision_scores.get("reward")
    if not isinstance(target_values, list) or len(target_values) != int(num_chunks):
        raise ValueError(
            f"Invalid ReCAP value_target length: expected={num_chunks}, got="
            f"{len(target_values) if isinstance(target_values, list) else type(target_values).__name__}"
        )
    if not isinstance(rewards, list) or len(rewards) != int(num_chunks):
        raise ValueError(
            f"Invalid ReCAP reward length: expected={num_chunks}, got="
            f"{len(rewards) if isinstance(rewards, list) else type(rewards).__name__}"
        )

    progress_scale = float(summary["progress_scale"])
    max_chunks = int(summary["max_chunks"])
    discount = float(summary["discount"])
    expected_values, expected_rewards = build_recap_reward_sequence(
        num_chunks=num_chunks,
        success=success,
        progress_scale=progress_scale,
        max_chunks=max_chunks,
        discount=discount,
    )
    for name, actual, expected in (
        ("value_target", target_values, expected_values),
        ("reward", rewards, expected_rewards),
    ):
        for idx, (actual_value, expected_value) in enumerate(zip(actual, expected)):
            if not math.isclose(float(actual_value), float(expected_value), rel_tol=0.0, abs_tol=atol):
                raise ValueError(
                    f"Invalid ReCAP {name} at chunk {idx}: "
                    f"actual={float(actual_value)}, expected={float(expected_value)}"
                )
    return discount
