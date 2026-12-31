"""OpenPI flow loss over actual action dimensions and valid episode timesteps."""

from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
import torch


def valid_time_mean(values, mask):
    """Average [batch, time, dim] values over each example's real timesteps."""
    if mask.dtype != torch.bool or mask.shape != values.shape[:2]:
        raise ValueError("action_mask must be a boolean [batch, time] mask")
    # The policy postprocessor returns physical-unit validation actions on CPU,
    # while its training mask remains on the model's CUDA device.
    mask = mask.to(device=values.device)
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Each action_mask must contain at least one valid timestep")
    return values.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / mask.sum(dim=1, keepdim=True)


def valid_flow_losses(policy, batch):
    """Return [batch, action_dim] losses, averaging each example's valid times."""
    mask = batch["action_mask"]
    images, image_masks = policy._preprocess_images(batch)
    actions = policy.prepare_action(batch)
    noise = policy.model.sample_noise(actions.shape, actions.device)
    times = policy.model.sample_time(len(actions), actions.device)
    losses = policy.model.forward(
        images,
        image_masks,
        batch[OBS_LANGUAGE_TOKENS],
        batch[OBS_LANGUAGE_ATTENTION_MASK],
        **({"state": policy.prepare_state(batch)} if policy.config.type == "pi0" else {}),
        actions=actions,
        noise=noise,
        time=times,
    )[:, :, : policy.config.output_features[ACTION].shape[0]]
    return valid_time_mean(losses, mask)


class MaskedFlowLoss:
    def forward(self, batch, reduction="mean"):
        if "action_mask" not in batch:
            return super().forward(batch, reduction=reduction)
        if reduction not in ("mean", "none"):
            raise ValueError(f"Unsupported OpenPI loss reduction: {reduction}")
        per_dim = valid_flow_losses(self, batch)
        per_sample = per_dim.mean(dim=-1)
        loss = per_sample if reduction == "none" else per_sample.mean()
        return loss, {
            "loss": per_sample.mean().detach().item(),
            "loss_per_dim": per_dim.mean(dim=0).detach().cpu().tolist(),
        }
