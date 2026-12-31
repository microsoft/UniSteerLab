"""Actor regression for NSL-AWR."""

import torch

AWR_LOSS_MODES = frozenset({"standard", "success_label_active_mean"})
SPLIT_REPLAY_REQUIRED_MODES = frozenset({"success_label_active_mean"})


def compute_awr_active_mask(
    raw_advantages: torch.Tensor,
    success_mask: torch.Tensor,
    *,
    loss_mode: str,
) -> torch.Tensor:
    if raw_advantages.shape != success_mask.shape:
        raise ValueError(
            "AWR active-mask inputs must have the same shape, got "
            f"raw_advantages={tuple(raw_advantages.shape)}, "
            f"success_mask={tuple(success_mask.shape)}"
        )
    if loss_mode == "standard":
        return torch.ones_like(success_mask, dtype=torch.bool)
    if loss_mode == "success_label_active_mean":
        return success_mask.to(dtype=torch.bool)
    raise ValueError(f"Unknown AWR loss mode: {loss_mode!r}")


def compute_awr_actor_loss(
    *,
    logprob: torch.Tensor,
    weights: torch.Tensor,
    entropy: torch.Tensor,
    entropy_coef: float,
    raw_advantages: torch.Tensor,
    success_mask: torch.Tensor,
    loss_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (
        logprob.shape
        == weights.shape
        == entropy.shape
        == raw_advantages.shape
        == success_mask.shape
    ):
        raise ValueError(
            "AWR actor-loss inputs must have the same shape, got "
            f"logprob={tuple(logprob.shape)}, weights={tuple(weights.shape)}, "
            f"entropy={tuple(entropy.shape)}, "
            f"raw_advantages={tuple(raw_advantages.shape)}, "
            f"success_mask={tuple(success_mask.shape)}"
        )
    active_mask = compute_awr_active_mask(
        raw_advantages,
        success_mask,
        loss_mode=loss_mode,
    )

    if not bool(active_mask.any()):
        raise RuntimeError(
            f"AWR loss mode {loss_mode!r} requires at least one active actor sample"
        )
    weighted_bc = weights.detach() * logprob.float()
    positive_loss = -weighted_bc[active_mask].mean()
    active_entropy = entropy.float()[active_mask].mean()
    actor_loss = positive_loss - float(entropy_coef) * active_entropy
    return actor_loss, positive_loss, active_mask.float().mean()
