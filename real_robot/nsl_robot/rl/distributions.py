"""Noise densities with explicit, intentionally distinct algorithm conventions."""

import math

import torch
from torch.nn import functional as F

SAC_ACTOR_DISTRIBUTION = "scaled_tanh_gaussian"


def gaussian_statistics(mean, logstd, actions):
    """PPO: joint log density, mean entropy and mean KL to the standard normal."""
    normal = torch.distributions.Normal(mean, logstd.exp())
    logprob = normal.log_prob(actions).sum(-1)
    entropy = normal.entropy().mean(-1)
    mean_kl = 0.5 * mean.square().mean()
    std_kl = (0.5 * logstd.mul(2).exp() - logstd - 0.5).mean()
    return logprob, entropy, mean_kl, std_kl


def sample_gaussian(mean, log_std, deterministic=False, temperature=1.0):
    """Unbounded actor: mean density; caller validates nonnegative temperature."""
    if deterministic or temperature == 0.0:
        action = mean
        log_prob = torch.zeros((mean.shape[0], 1), device=mean.device, dtype=mean.dtype)
    else:
        normal = torch.distributions.Normal(mean, log_std.exp() * temperature)
        action = normal.rsample()
        log_prob = normal.log_prob(action).sum(dim=-1, keepdim=True) / float(action.shape[-1])
    return action, log_prob, mean


def sample_scaled_tanh_gaussian(mean, log_std, action_limit, deterministic=False, temperature=1.0):
    """NSL-SAC: mean density including the stable tanh and scale Jacobians."""
    if deterministic or temperature == 0.0:
        action = action_limit * mean.tanh()
        return action, torch.zeros_like(mean[:, :1]), action
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("SAC sampling temperature must be finite and positive")
    normal = torch.distributions.Normal(mean, log_std.exp() * temperature)
    pre_tanh = normal.rsample()
    log_det = math.log(action_limit) + 2 * (math.log(2.0) - pre_tanh - F.softplus(-2 * pre_tanh))
    logprob = (normal.log_prob(pre_tanh) - log_det).mean(-1, keepdim=True)
    return action_limit * pre_tanh.tanh(), logprob, action_limit * mean.tanh()


def evaluate_gaussian(mean, log_std, actions, *, average_entropy=False):
    normal = torch.distributions.Normal(mean, log_std.exp())
    log_prob = normal.log_prob(actions).sum(dim=-1) / float(actions.shape[-1])
    entropy = normal.entropy().sum(dim=-1)
    if average_entropy:
        entropy = entropy / float(actions.shape[-1])
    return log_prob.float(), entropy.float()
