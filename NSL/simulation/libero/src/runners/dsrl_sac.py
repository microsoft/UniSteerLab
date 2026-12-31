# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import src.runners.dsrl_base as dsrl_base_runner_module
from src.envs.libero.libero_env_ray import LiberoEnvRayParallel
from src.models.embodiment.modules.entropy_tunning import EntropyTemperature
from src.models.embodiment.modules.gaussian_policy_unsquashed import (
    GaussianPolicy as UnsquashedGaussianPolicy,
)
from src.runners.dsrl_base import (
    GPU_TRAINING_TIME_SEMANTICS,
    ActorObservation,
    LiberoDSRLBaseRunner,
)
from src.runners.dsrl_replay import (
    SACLiteReplayBuffer,
    SuccessFailureSACReplayBuffer,
    Transition,
    UniformCompletedReplayBuffer,
)
from src.runners.dsrl_value import (
    DSRLDistributionalValueNet,
    DSRLScalarValueNet,
)
from src.utils.dsrl_checkpoint import (
    capture_rng_state,
    restore_rng_state,
    validate_rank_payload_metadata,
)

_LOG_2PI = float(torch.log(torch.tensor(2.0 * torch.pi)).item())

_STREAM_ACTOR_AVG_KEYS = frozenset(
    {
        "actor_loss",
        "actor_entropy",
        "actor_entropy_closed_form",
        "actor_logprob_mean",
        "actor_q_mean",
        "actor_grad_norm",
    }
)
_STREAM_ALPHA_AVG_KEYS = frozenset({"alpha_loss", "alpha_grad_norm"})
_STREAM_LAST_VALUE_KEYS = frozenset({"alpha", "total_sac_actor_updates"})
_STREAM_COUNTER_KEYS = frozenset({"critic_updates", "actor_updates", "alpha_updates"})


def sample_scaled_tanh_gaussian(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    *,
    action_limit: float,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``action_limit * tanh(N(mean, std))`` with normalized log-prob."""
    limit = float(action_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(f"action_limit must be finite and > 0, got {action_limit}")
    if mean.shape != log_std.shape or mean.ndim != 2:
        raise ValueError(
            "mean and log_std must have the same [B,D] shape, got "
            f"mean={tuple(mean.shape)} log_std={tuple(log_std.shape)}"
        )

    if deterministic:
        action = limit * torch.tanh(mean)
        log_prob = torch.zeros(mean.shape[0], dtype=mean.dtype, device=mean.device)
    else:
        normal = torch.distributions.Normal(mean, torch.exp(log_std))
        pre_tanh = normal.rsample()
        action = limit * torch.tanh(pre_tanh)
        log_abs_det = math.log(limit) + 2.0 * (
            math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh)
        )
        log_prob = (normal.log_prob(pre_tanh) - log_abs_det).sum(dim=-1)
        log_prob = log_prob / float(mean.shape[-1])

    return action.unsqueeze(1), log_prob


class DSRLSACTwinQCritic(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        num_layers: int,
        use_layer_norm: bool,
    ):
        super().__init__()
        input_dim = state_dim + action_dim
        self.q1 = self._build_mlp(input_dim, hidden_dim, 1, num_layers, use_layer_norm)
        self.q2 = self._build_mlp(input_dim, hidden_dim, 1, num_layers, use_layer_norm)

    @staticmethod
    def _build_mlp(
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        use_layer_norm: bool,
    ) -> nn.Sequential:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")
        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if actions.dim() == 3:
            actions = actions[:, 0, :]
        features = torch.cat([states.float(), actions.float()], dim=-1)
        q1 = self.q1(features).squeeze(-1)
        q2 = self.q2(features).squeeze(-1)
        return q1, q2


class LiberoDSRLSACTrainer(LiberoDSRLBaseRunner):
    """DSRL-SAC DDP runner with trajectory-completion-triggered SAC updates."""

    requires_next_actor_pixels = True

    def _create_sac_split_replay_buffer(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        success_sample_ratio: float,
        recent_success_window: int,
    ) -> SuccessFailureSACReplayBuffer:
        return SuccessFailureSACReplayBuffer(
            success_capacity=success_capacity,
            failure_capacity=failure_capacity,
            num_envs=self.train_envs_per_device,
            success_sample_ratio=success_sample_ratio,
            verbose=self.rank == 0,
            recent_success_window=recent_success_window,
        )

    def __init__(self, cfg: DictConfig):
        self._bind_egl_device_for_ray_rank()
        super().__init__(cfg)

        self._initialize_sac_actor_and_legacy_value_rng(cfg)

        ddp_kwargs: dict[str, Any] = {}
        if self.device.type == "cuda":
            ddp_kwargs["device_ids"] = [self.local_rank]
            ddp_kwargs["output_device"] = self.local_rank

        self.sac_global_minibatch_size = int(cfg.algorithm.dsrl_sac_minibatch_size)
        if self.sac_global_minibatch_size <= 0:
            raise ValueError(
                "algorithm.dsrl_sac_minibatch_size must be > 0, "
                f"got {self.sac_global_minibatch_size}"
            )
        if (
            not self.centralized_actor_learner
            and self.sac_global_minibatch_size % self.world_size != 0
        ):
            raise ValueError(
                "algorithm.dsrl_sac_minibatch_size is interpreted as a global minibatch size and "
                f"must be divisible by world_size={self.world_size}, got {self.sac_global_minibatch_size}"
            )
        self.local_minibatch_size = (
            self.sac_global_minibatch_size
            if self.centralized_actor_learner
            else self.sac_global_minibatch_size // self.world_size
        )
        self.global_minibatch_size = self.sac_global_minibatch_size

        self.sac_utd_ratio = float(cfg.algorithm.dsrl_sac_utd_ratio)
        if self.sac_utd_ratio <= 0.0:
            raise ValueError(
                f"algorithm.dsrl_sac_utd_ratio must be > 0, got {self.sac_utd_ratio}"
            )
        self.sac_replay_capacity_in_iters = float(
            cfg.algorithm.dsrl_sac_replay_buffer_capacity_in_iters
        )
        if self.sac_replay_capacity_in_iters <= 0.0:
            raise ValueError(
                "algorithm.dsrl_sac_replay_buffer_capacity_in_iters must be > 0, "
                f"got {self.sac_replay_capacity_in_iters}"
            )
        self.sac_alpha = float(cfg.algorithm.dsrl_sac_alpha)
        if self.sac_alpha < 0.0:
            raise ValueError(
                f"algorithm.dsrl_sac_alpha must be >= 0, got {self.sac_alpha}"
            )
        entropy_tuning_cfg = cfg.algorithm.get("dsrl_sac_entropy_tuning")
        self.sac_entropy_tuning_enabled = False
        self.sac_target_entropy = 0.0
        self.sac_alpha_type = "fixed_alpha"
        self.sac_alpha_lr = 0.0
        self.sac_alpha_clip_grad = 0.0
        self.alpha_optimizer = None
        self.entropy_temp = None
        if entropy_tuning_cfg is not None:
            self.sac_entropy_tuning_enabled = bool(entropy_tuning_cfg.enabled)
        if self.sac_entropy_tuning_enabled:
            if self.sac_alpha <= 0.0:
                raise ValueError(
                    "algorithm.dsrl_sac_alpha must be > 0 when dsrl_sac_entropy_tuning is enabled, "
                    f"got {self.sac_alpha}"
                )
            self.sac_target_entropy = float(entropy_tuning_cfg.target_entropy)
            if self.sac_target_entropy < 0.0:
                raise ValueError(
                    "algorithm.dsrl_sac_entropy_tuning.target_entropy must be >= 0, "
                    f"got {self.sac_target_entropy}"
                )
            self.sac_alpha_type = str(entropy_tuning_cfg.alpha_type)
            self.entropy_temp = EntropyTemperature(
                initial_alpha=self.sac_alpha,
                alpha_type=self.sac_alpha_type,
                device=self.device,
                dtype=torch.float32,
            )
            self.sac_alpha_lr = float(entropy_tuning_cfg.optim.lr)
            self.sac_alpha_clip_grad = float(entropy_tuning_cfg.optim.clip_grad)
            self.alpha_optimizer = torch.optim.Adam(
                self.entropy_temp.parameters(),
                lr=self.sac_alpha_lr,
            )
        self.sac_target_tau = float(cfg.algorithm.dsrl_sac_target_tau)
        if not (0.0 < self.sac_target_tau <= 1.0):
            raise ValueError(
                "algorithm.dsrl_sac_target_tau must be in (0, 1], "
                f"got {self.sac_target_tau}"
            )
        self.sac_value_no_entropy_backup = bool(
            cfg.algorithm.get("dsrl_sac_value_no_entropy_backup", False)
        )
        self.sac_actor_update_interval = int(
            cfg.algorithm.get("dsrl_sac_actor_update_interval", 1)
        )
        if self.sac_actor_update_interval <= 0:
            raise ValueError(
                "algorithm.dsrl_sac_actor_update_interval must be > 0, "
                f"got {self.sac_actor_update_interval}"
            )
        self.sac_recent_success_window = int(
            cfg.algorithm.get("dsrl_sac_recent_success_window", 200)
        )
        if self.sac_recent_success_window <= 0:
            raise ValueError(
                "algorithm.dsrl_sac_recent_success_window must be > 0, "
                f"got {self.sac_recent_success_window}"
            )
        raw_noise_action_limit = cfg.algorithm.get("dsrl_sac_noise_action_limit")
        self.sac_noise_action_limit = (
            None if raw_noise_action_limit is None else float(raw_noise_action_limit)
        )
        if self.sac_noise_action_limit is not None and (
            not math.isfinite(self.sac_noise_action_limit)
            or self.sac_noise_action_limit <= 0.0
        ):
            raise ValueError(
                "algorithm.dsrl_sac_noise_action_limit must be null or finite and > 0, "
                f"got {raw_noise_action_limit}"
            )
        self.sac_noise_action_limit_start_epoch = int(
            cfg.algorithm.get("dsrl_sac_noise_action_limit_start_epoch", 0)
        )
        if self.sac_noise_action_limit_start_epoch < 0:
            raise ValueError(
                "algorithm.dsrl_sac_noise_action_limit_start_epoch must be >= 0, "
                f"got {self.sac_noise_action_limit_start_epoch}"
            )
        if (
            self.sac_noise_action_limit is None
            and self.sac_noise_action_limit_start_epoch != 0
        ):
            raise ValueError(
                "algorithm.dsrl_sac_noise_action_limit_start_epoch requires "
                "dsrl_sac_noise_action_limit to be set"
            )
        multitask_cfg = cfg.runner.get("multitask_actor_learner")
        multitask_enabled = multitask_cfg is not None and bool(
            multitask_cfg.get("enabled", False)
        )
        if self.sac_noise_action_limit_start_epoch > 0 and not multitask_enabled:
            raise ValueError(
                "A delayed SAC noise action limit requires the multitask actor-learner "
                "because the single-task runner has no epoch boundary"
            )
        self.sac_initial_rollout_bypass = bool(
            cfg.algorithm.get("dsrl_sac_initial_rollout_bypass", False)
        )
        if self.sac_initial_rollout_bypass and self.sac_noise_action_limit is None:
            raise ValueError(
                "algorithm.dsrl_sac_initial_rollout_bypass requires "
                "dsrl_sac_noise_action_limit to be set"
            )
        if (
            self.sac_initial_rollout_bypass
            and self.sac_noise_action_limit_start_epoch != 0
        ):
            raise ValueError(
                "algorithm.dsrl_sac_initial_rollout_bypass requires "
                "dsrl_sac_noise_action_limit_start_epoch=0 because only rollout "
                "sampling is bypassed before the first actor update"
            )
        self.sac_noise_action_epoch = 0
        self.sac_noise_action_limit_active = (
            self.sac_noise_action_limit is not None
            and self.sac_noise_action_limit_start_epoch == 0
        )
        split_replay_cfg = cfg.algorithm.get("dsrl_sac_split_replay")
        self.sac_split_replay_enabled = False
        self.sac_split_success_capacity_in_iters = 0.0
        self.sac_split_failure_capacity_in_iters = 0.0
        self.sac_split_success_sample_ratio = 0.5
        self.success_replay_capacity = 0
        self.failure_replay_capacity = 0
        if split_replay_cfg is not None:
            self.sac_split_replay_enabled = bool(split_replay_cfg.enabled)
        if self.sac_split_replay_enabled:
            self.sac_split_success_capacity_in_iters = float(
                split_replay_cfg.success_capacity_in_iters
            )
            self.sac_split_failure_capacity_in_iters = float(
                split_replay_cfg.failure_capacity_in_iters
            )
            self.sac_split_success_sample_ratio = float(
                split_replay_cfg.success_sample_ratio
            )
            if self.sac_split_success_capacity_in_iters <= 0.0:
                raise ValueError(
                    "algorithm.dsrl_sac_split_replay.success_capacity_in_iters must be > 0, "
                    f"got {self.sac_split_success_capacity_in_iters}"
                )
            if self.sac_split_failure_capacity_in_iters <= 0.0:
                raise ValueError(
                    "algorithm.dsrl_sac_split_replay.failure_capacity_in_iters must be > 0, "
                    f"got {self.sac_split_failure_capacity_in_iters}"
                )
            if not (0.0 < self.sac_split_success_sample_ratio < 1.0):
                raise ValueError(
                    "algorithm.dsrl_sac_split_replay.success_sample_ratio must be in (0, 1), "
                    f"got {self.sac_split_success_sample_ratio}"
                )
        td_mc_aux_cfg = cfg.algorithm.get("dsrl_sac_td_mc_auxiliary")
        self.sac_td_mc_aux_enabled = False
        self.sac_td_mc_aux_loss_weight = 0.0
        if td_mc_aux_cfg is not None:
            self.sac_td_mc_aux_enabled = bool(td_mc_aux_cfg.enabled)
        if self.sac_td_mc_aux_enabled:
            self.sac_td_mc_aux_loss_weight = float(td_mc_aux_cfg.loss_weight)
            if self.sac_td_mc_aux_loss_weight <= 0.0:
                raise ValueError(
                    "algorithm.dsrl_sac_td_mc_auxiliary.loss_weight must be > 0 when enabled, "
                    f"got {self.sac_td_mc_aux_loss_weight}"
                )

        if self.sac_split_replay_enabled:
            self.success_replay_capacity = self._resolve_sac_split_replay_capacity(
                self.sac_split_success_capacity_in_iters
            )
            self.failure_replay_capacity = self._resolve_sac_split_replay_capacity(
                self.sac_split_failure_capacity_in_iters
            )
            self.replay_capacity = (
                self.success_replay_capacity + self.failure_replay_capacity
            )
            self.replay_buffer = self._create_sac_split_replay_buffer(
                success_capacity=self.success_replay_capacity,
                failure_capacity=self.failure_replay_capacity,
                success_sample_ratio=self.sac_split_success_sample_ratio,
                recent_success_window=self.sac_recent_success_window,
            )
            if isinstance(self.replay_buffer, UniformCompletedReplayBuffer):
                self.sac_split_replay_enabled = False
            else:
                self.replay_buffer._balanced_batch_sizes(self.local_minibatch_size)
        else:
            self.replay_capacity = int(
                math.ceil(
                    self.train_local_transitions_per_iter
                    * self.sac_replay_capacity_in_iters
                )
            )
            if self.replay_capacity % self.train_envs_per_device != 0:
                self.replay_capacity = (
                    (self.replay_capacity + self.train_envs_per_device - 1)
                    // self.train_envs_per_device
                ) * self.train_envs_per_device
            self.replay_buffer = SACLiteReplayBuffer(
                capacity=self.replay_capacity,
                num_envs=self.train_envs_per_device,
                recent_success_window=self.sac_recent_success_window,
                verbose=self.rank == 0,
            )
        self.sac_min_replay_size = self.local_minibatch_size

        self.critic_updates_per_iter_float = (
            self.sac_utd_ratio
            * float(self.train_global_transitions_per_iter)
            / float(self.global_minibatch_size)
        )
        self.critic_updates_per_iter = dsrl_base_runner_module._round_nonnegative_count(
            self.critic_updates_per_iter_float,
            name="critic_updates_per_iter",
            min_count=1,
        )
        self.actor_updates_per_iter = int(
            math.ceil(
                float(self.critic_updates_per_iter)
                / float(self.sac_actor_update_interval)
            )
        )
        self.actor_sample_draws_per_iter = (
            self.actor_updates_per_iter * self.global_minibatch_size
        )
        self.critic_total_updates_per_iter = self.critic_updates_per_iter
        self.critic_total_sample_draws_per_iter = (
            self.critic_updates_per_iter * self.global_minibatch_size
        )
        self.actor_update_ratio_achieved = float(
            self.actor_sample_draws_per_iter
        ) / float(self.train_global_transitions_per_iter)
        self.critic_total_update_ratio_achieved = float(
            self.critic_total_sample_draws_per_iter
        ) / float(self.train_global_transitions_per_iter)
        self.streaming_critic_update_budget = 0.0
        self.streaming_critic_update_index = 0
        self.total_sac_actor_updates = 0
        self._stream_iter_metric_sums: dict[str, float] = {}
        self._stream_iter_critic_updates = 0.0
        self._stream_iter_actor_updates = 0.0
        self._stream_iter_global_new_chunks = 0.0
        self._stream_iter_local_new_chunks = 0.0
        self._stream_iter_update_events = 0.0
        self._stream_iter_not_ready_events = 0.0
        self._stream_iter_gpu_training_timings = []

        self.sac_actor_lr = float(cfg.actor.optim.dsrl_sac_actor_lr)
        self.sac_critic_lr = float(cfg.actor.optim.dsrl_sac_critic_lr)
        self.sac_critic_num_layers = int(cfg.actor.model.dsrl_sac_critic_num_layers)
        self.sac_critic_layer_norm = bool(
            cfg.actor.model.get("dsrl_sac_critic_layer_norm", False)
        )
        if self.sac_critic_num_layers <= 0:
            raise ValueError(
                f"actor.model.dsrl_sac_critic_num_layers must be > 0, got {self.sac_critic_num_layers}"
            )

        critic_module = DSRLSACTwinQCritic(
            state_dim=self.state_dim,
            action_dim=self.dsrl_actor_output_dim,
            hidden_dim=self.dsrl_hidden_dim,
            num_layers=self.sac_critic_num_layers,
            use_layer_norm=self.sac_critic_layer_norm,
        ).to(self.device)
        self.target_critic = copy.deepcopy(critic_module).to(self.device)
        self.target_critic.requires_grad_(False)
        self.critic = (
            critic_module
            if self.centralized_actor_learner
            else DistributedDataParallel(critic_module, **ddp_kwargs)
        )

        self.actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=self.sac_actor_lr,
            betas=(
                float(cfg.actor.optim.adam_beta1),
                float(cfg.actor.optim.adam_beta2),
            ),
            eps=float(cfg.actor.optim.adam_eps),
            weight_decay=float(cfg.actor.optim.weight_decay),
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=self.sac_critic_lr,
            betas=(
                float(cfg.actor.optim.adam_beta1),
                float(cfg.actor.optim.adam_beta2),
            ),
            eps=float(cfg.actor.optim.adam_eps),
            weight_decay=float(cfg.actor.optim.weight_decay),
        )

        train_env_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.env.train, resolve=True)
        )
        train_env_cfg.total_num_envs = self.train_envs_per_device
        replacement_train_env = self._build_ray_env(train_env_cfg)
        self.env.close()
        self.env = replacement_train_env

        if self.eval_env is not None:
            eval_env_cfg = OmegaConf.create(
                OmegaConf.to_container(cfg.env.eval, resolve=True)
            )
            eval_env_cfg.total_num_envs = self.eval_envs_per_device
            replacement_eval_env = self._build_ray_env(eval_env_cfg)
            self.eval_env.close()
            self.eval_env = replacement_eval_env

        self._configure_checkpoint_identity("dsrl_sac")
        self.resume_dir = self._resolve_sac_resume_dir(
            cfg.runner.get("resume_dir", None)
        )
        self.start_iter_idx = 0
        self.resume_replay_restored = False
        if self.resume_dir is not None:
            self.start_iter_idx = self._load_sac_checkpoint(self.resume_dir)
        self._validate_resume_boundary(self.start_iter_idx)

        if self.rank == 0:
            init_summary = {
                "dsrl_model_variant": self.dsrl_model_variant,
                "max_iters": self.max_iters,
                "train_envs_per_device": self.train_envs_per_device,
                "eval_envs_per_device": self.eval_envs_per_device,
                "train_global_num_envs": self.train_global_num_envs,
                "eval_global_num_envs": self.eval_global_num_envs,
                "num_execute_steps": self.num_execute_steps,
                "train_chunks_per_iter": self.train_chunks_per_iter,
                "train_global_transitions_per_iter": self.train_global_transitions_per_iter,
                "state_dim": self.state_dim,
                "dsrl_actor_output_dim": self.dsrl_actor_output_dim,
                "dsrl_hidden_dim": self.dsrl_hidden_dim,
                "dsrl_actor_num_layers": self.dsrl_actor_num_layers,
                "dsrl_sac_critic_num_layers": self.sac_critic_num_layers,
                "dsrl_sac_critic_layer_norm": self.sac_critic_layer_norm,
                "actor_lr": self.sac_actor_lr,
                "critic_lr": self.sac_critic_lr,
                "chunk_gamma": self.chunk_gamma,
                "global_minibatch_size": self.global_minibatch_size,
                "local_minibatch_size": self.local_minibatch_size,
                "sac_utd_ratio": self.sac_utd_ratio,
                "critic_updates_per_iter_float": self.critic_updates_per_iter_float,
                "critic_updates_per_iter": self.critic_updates_per_iter,
                "actor_update_interval": self.sac_actor_update_interval,
                "actor_updates_per_iter": self.actor_updates_per_iter,
                "streaming_updates_enabled": True,
                "streaming_update_trigger": "completed_trajectory",
                "actor_update_ratio_achieved": self.actor_update_ratio_achieved,
                "critic_total_update_ratio_achieved": self.critic_total_update_ratio_achieved,
                "sac_alpha": self.sac_alpha,
                "sac_entropy_tuning_enabled": self.sac_entropy_tuning_enabled,
                "sac_target_entropy": self.sac_target_entropy,
                "sac_alpha_type": self.sac_alpha_type,
                "sac_alpha_lr": self.sac_alpha_lr,
                "sac_alpha_clip_grad": self.sac_alpha_clip_grad,
                "sac_target_tau": self.sac_target_tau,
                "sac_value_no_entropy_backup": self.sac_value_no_entropy_backup,
                "sac_noise_action_limit": self.sac_noise_action_limit,
                "sac_noise_action_limit_start_epoch": self.sac_noise_action_limit_start_epoch,
                "sac_noise_action_limit_active": self.sac_noise_action_limit_active,
                "sac_initial_rollout_bypass": self.sac_initial_rollout_bypass,
                "total_sac_actor_updates": self.total_sac_actor_updates,
                "sac_td_mc_aux_enabled": self.sac_td_mc_aux_enabled,
                "sac_td_mc_aux_loss_weight": self.sac_td_mc_aux_loss_weight,
                "sac_split_replay_enabled": self.sac_split_replay_enabled,
                "sac_split_success_capacity_in_iters": self.sac_split_success_capacity_in_iters,
                "sac_split_failure_capacity_in_iters": self.sac_split_failure_capacity_in_iters,
                "sac_split_success_sample_ratio": self.sac_split_success_sample_ratio,
                "success_replay_capacity": self.success_replay_capacity,
                "failure_replay_capacity": self.failure_replay_capacity,
                "replay_capacity_in_iters": self.sac_replay_capacity_in_iters,
                "replay_capacity": self.replay_capacity,
                "sac_min_replay_size": self.sac_min_replay_size,
                "recent_success_window": self.sac_recent_success_window,
                "resume_dir": str(self.resume_dir)
                if self.resume_dir is not None
                else "",
                "start_iter_idx": self.start_iter_idx,
                "resume_replay_restored": self.resume_replay_restored,
                "world_size": self.world_size,
                "log_path": str(self.log_path),
                "checkpoint_root_dir": str(self.checkpoint_root_dir),
            }
            print(
                f"[ray][dsrl_sac][init] {json.dumps(init_summary, sort_keys=True)}",
                flush=True,
            )
            print(
                "[ray][dsrl_sac] rollout backend switched to ray "
                f"(train_local_envs={self.train_envs_per_device})",
                flush=True,
            )

    def _initialize_sac_actor_and_legacy_value_rng(self, cfg: DictConfig) -> None:
        actor_log_std_init = float(cfg.actor.model.get("init_actor_logstd", 0.0))
        if getattr(self, "uses_actor_pixels", False):
            actor_module = self._build_real_robot_aligned_actor()
        else:
            actor_module = UnsquashedGaussianPolicy(
                input_dim=self.state_dim,
                output_dim=self.dsrl_actor_output_dim,
                hidden_dims=self.dsrl_actor_hidden_dims,
                log_std_init=actor_log_std_init,
                action_horizon=1,
                freeze_log_std=self.freeze_actor_logstd,
            )

        value_num_layers = int(cfg.actor.model.dsrl_value_num_layers)
        if value_num_layers <= 0:
            raise ValueError(
                f"actor.model.dsrl_value_num_layers must be > 0, got {value_num_layers}"
            )
        value_head_type = str(
            cfg.actor.model.get("dsrl_value_head_type", "scalar")
        ).lower()
        if value_head_type == "scalar":
            legacy_value_net = DSRLScalarValueNet(
                self.state_dim,
                hidden_dim=self.dsrl_hidden_dim,
                num_layers=value_num_layers,
            )
        elif value_head_type == "distributional":
            legacy_value_net = DSRLDistributionalValueNet(
                self.state_dim,
                hidden_dim=self.dsrl_hidden_dim,
                num_layers=value_num_layers,
                v_min=float(cfg.actor.model.get("dsrl_value_v_min", 0.0)),
                v_max=float(cfg.actor.model.get("dsrl_value_v_max", 1.0)),
                n_bins=int(cfg.actor.model.get("dsrl_value_n_bins", 16)),
            )
        else:
            raise ValueError(
                "actor.model.dsrl_value_head_type must be either 'scalar' or "
                f"'distributional', got {value_head_type}"
            )

        actor_module.to(self.device)
        legacy_value_net.to(self.device)
        ddp_kwargs: dict[str, Any] = {}
        if self.device.type == "cuda":
            ddp_kwargs["device_ids"] = [self.local_rank]
            ddp_kwargs["output_device"] = self.local_rank
        if self.centralized_actor_learner:
            self.actor = actor_module
            legacy_value_ddp = legacy_value_net
        else:
            self.actor = DistributedDataParallel(actor_module, **ddp_kwargs)
            legacy_value_ddp = DistributedDataParallel(legacy_value_net, **ddp_kwargs)

        legacy_actor_lr = float(cfg.actor.optim.dsrl_actor_lr)
        legacy_value_lr = float(cfg.actor.optim.dsrl_value_lr)
        optimizer_kwargs = {
            "betas": (
                float(cfg.actor.optim.adam_beta1),
                float(cfg.actor.optim.adam_beta2),
            ),
            "eps": float(cfg.actor.optim.adam_eps),
            "weight_decay": float(cfg.actor.optim.weight_decay),
        }
        legacy_actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=legacy_actor_lr,
            **optimizer_kwargs,
        )
        legacy_value_optimizer = torch.optim.AdamW(
            legacy_value_ddp.parameters(),
            lr=legacy_value_lr,
            **optimizer_kwargs,
        )

        del legacy_actor_optimizer
        del legacy_value_optimizer
        del legacy_value_ddp
        del legacy_value_net

    def _current_sac_alpha(self) -> float:
        if self.entropy_temp is None:
            return float(self.sac_alpha)
        return float(self.entropy_temp.alpha)

    @staticmethod
    def _compute_sac_target(
        rewards: torch.Tensor,
        dones: torch.Tensor,
        next_q1: torch.Tensor,
        next_q2: torch.Tensor,
        next_logprob: torch.Tensor,
        gamma: float,
        alpha: float,
        use_entropy_backup: bool = True,
    ) -> torch.Tensor:
        soft_next_value = torch.min(next_q1, next_q2).float()
        if use_entropy_backup:
            soft_next_value = soft_next_value - float(alpha) * next_logprob.float()
        return rewards.float() + (
            (1.0 - dones.float()) * float(gamma) * soft_next_value.float()
        )

    @staticmethod
    def _compute_sac_actor_loss(
        q1: torch.Tensor,
        q2: torch.Tensor,
        logprob: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        return (float(alpha) * logprob.float() - torch.min(q1, q2).float()).mean()

    @staticmethod
    def _compute_sac_critic_loss(
        q1: torch.Tensor,
        q2: torch.Tensor,
        td_target: torch.Tensor,
        mc_returns: torch.Tensor,
        mc_return_mask: torch.Tensor,
        mc_loss_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        td_loss = F.mse_loss(q1.float(), td_target.float()) + F.mse_loss(
            q2.float(), td_target.float()
        )
        mc_aux_loss = torch.zeros((), dtype=torch.float32, device=q1.device)
        if mc_loss_weight > 0.0 and bool(torch.any(mc_return_mask).item()):
            valid_mc_returns = mc_returns[mc_return_mask]
            mc_aux_loss = F.mse_loss(
                q1[mc_return_mask].float(), valid_mc_returns.float()
            ) + F.mse_loss(q2[mc_return_mask].float(), valid_mc_returns.float())
        total_loss = td_loss + float(mc_loss_weight) * mc_aux_loss
        return total_loss, td_loss, mc_aux_loss, mc_return_mask.float().mean()

    @staticmethod
    def _compute_sac_alpha_loss(
        entropy: torch.Tensor,
        target_entropy: float,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        return alpha.float() * (entropy.float().mean().detach() - float(target_entropy))

    @staticmethod
    def _compute_gaussian_closed_form_entropy(
        log_std: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sum(0.5 * (1.0 + _LOG_2PI) + log_std.float(), dim=-1) / float(
            log_std.shape[-1]
        )

    def _resolve_sac_split_replay_capacity(self, capacity_in_iters: float) -> int:
        capacity = int(
            math.ceil(self.train_local_transitions_per_iter * float(capacity_in_iters))
        )
        if capacity % self.train_envs_per_device != 0:
            capacity = (
                (capacity + self.train_envs_per_device - 1)
                // self.train_envs_per_device
            ) * self.train_envs_per_device
        return capacity

    def _resolve_sac_resume_dir(self, raw_resume_dir: Any) -> Path | None:
        return self._resolve_dsrl_resume_dir(
            raw_resume_dir,
            algorithm_label="DSRL-SAC",
        )

    def _load_sac_checkpoint(self, checkpoint_dir: Path) -> int:
        committed_metadata = self._validate_checkpoint_for_resume(checkpoint_dir)
        checkpoint_path = self._checkpoint_rank_path(checkpoint_dir, self.rank)
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        metadata = payload.get("metadata", {})
        validate_rank_payload_metadata(
            metadata,
            committed_metadata,
            rank=self.rank,
        )
        self._validate_checkpoint_boundary_metadata(metadata)

        actor_state_dict = payload.get("actor_state_dict")
        critic_state_dict = payload.get("critic_state_dict")
        target_critic_state_dict = payload.get("target_critic_state_dict")
        actor_optimizer_state_dict = payload.get("actor_optimizer_state_dict")
        critic_optimizer_state_dict = payload.get("critic_optimizer_state_dict")
        if actor_state_dict is None:
            raise KeyError(f"actor_state_dict missing in {checkpoint_path}")
        if critic_state_dict is None:
            raise KeyError(f"critic_state_dict missing in {checkpoint_path}")
        if target_critic_state_dict is None:
            raise KeyError(f"target_critic_state_dict missing in {checkpoint_path}")
        if actor_optimizer_state_dict is None:
            raise KeyError(f"actor_optimizer_state_dict missing in {checkpoint_path}")
        if critic_optimizer_state_dict is None:
            raise KeyError(f"critic_optimizer_state_dict missing in {checkpoint_path}")

        actor_module = (
            self.actor.module if hasattr(self.actor, "module") else self.actor
        )
        critic_module = (
            self.critic.module if hasattr(self.critic, "module") else self.critic
        )
        actor_module.load_state_dict(actor_state_dict)
        critic_module.load_state_dict(critic_state_dict)
        self.target_critic.load_state_dict(target_critic_state_dict)
        self.actor_optimizer.load_state_dict(actor_optimizer_state_dict)
        self.critic_optimizer.load_state_dict(critic_optimizer_state_dict)

        replay_state_dict = payload.get("replay_state_dict")
        if replay_state_dict is None:
            raise KeyError(f"replay_state_dict missing in {checkpoint_path}")
        self.replay_buffer.load_state_dict(replay_state_dict)
        self.resume_replay_restored = True
        self._restore_checkpoint_boundary(payload.get("environment_state"))
        gpu_training_time_restored = self._restore_gpu_training_time_from_checkpoint(
            payload,
            checkpoint_path=checkpoint_path,
        )

        entropy_temp_state_dict = payload.get("entropy_temp_state_dict")
        alpha_optimizer_state_dict = payload.get("alpha_optimizer_state_dict")
        if self.entropy_temp is not None:
            if entropy_temp_state_dict is None:
                raise KeyError(f"entropy_temp_state_dict missing in {checkpoint_path}")
            self.entropy_temp.load_state_dict(entropy_temp_state_dict)
        if self.alpha_optimizer is not None:
            if alpha_optimizer_state_dict is None:
                raise KeyError(
                    f"alpha_optimizer_state_dict missing in {checkpoint_path}"
                )
            self.alpha_optimizer.load_state_dict(alpha_optimizer_state_dict)

        self.streaming_critic_update_budget = float(
            metadata.get("streaming_critic_update_budget", 0.0)
        )
        self.streaming_critic_update_index = int(
            metadata.get("streaming_critic_update_index", 0)
        )
        raw_total_actor_updates = metadata.get("total_sac_actor_updates")
        if raw_total_actor_updates is None:
            if self.sac_initial_rollout_bypass:
                raise KeyError(
                    f"total_sac_actor_updates missing in {checkpoint_path} for "
                    "dsrl_sac_initial_rollout_bypass=true"
                )
            self.total_sac_actor_updates = 0
        else:
            self.total_sac_actor_updates = int(raw_total_actor_updates)
            if self.total_sac_actor_updates < 0:
                raise ValueError(
                    "total_sac_actor_updates must be non-negative, got "
                    f"{self.total_sac_actor_updates} in {checkpoint_path}"
                )
        rng_restored = restore_rng_state(
            payload.get("rng_state"),
            device=self.device,
        )

        next_iter_idx = int(committed_metadata["next_iter_idx"])
        if next_iter_idx <= 0:
            raise ValueError(f"Invalid checkpoint next_iter_idx={next_iter_idx}")
        if self.rank == 0:
            print(
                "[ray][dsrl_sac][resume] loaded checkpoint "
                f"dir={checkpoint_dir} next_iter_idx={next_iter_idx} "
                f"rng_restored={rng_restored} replay_restored=True "
                f"gpu_training_time_restored={gpu_training_time_restored} "
                f"total_sac_actor_updates={self.total_sac_actor_updates} "
                "environment_boundary_restored=True live_simulator_restored=False",
                flush=True,
            )
        return next_iter_idx

    @staticmethod
    def _bind_egl_device_for_ray_rank() -> None:
        if "LOCAL_RANK" not in os.environ:
            return
        local_rank = int(os.environ["LOCAL_RANK"])
        visible_devices_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible_devices_raw:
            visible_device_ids = [
                int(token.strip())
                for token in visible_devices_raw.split(",")
                if token.strip() != ""
            ]
            if local_rank < len(visible_device_ids):
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(visible_device_ids[local_rank])
                return
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)

    def _build_ray_env(self, env_cfg):
        return LiberoEnvRayParallel(
            cfg=env_cfg,
            num_envs=int(env_cfg.total_num_envs),
            seed_offset=self.rank,
            total_num_processes=self.world_size,
            worker_info=None,
        )

    def _sample_noise_policy(
        self,
        observation: ActorObservation,
        deterministic: bool,
        *,
        for_update: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.actor(observation)
        actor_mean = distribution.mean
        actor_logstd = torch.log(distribution.stddev)
        if self._sac_initial_rollout_bypass_active(
            deterministic=deterministic,
            for_update=for_update,
        ):
            standard_normal = torch.distributions.Normal(
                torch.zeros_like(actor_mean),
                torch.ones_like(actor_mean),
            )
            sampled = standard_normal.sample()
            noise_latent = sampled.unsqueeze(1)
            logprob = standard_normal.log_prob(sampled).mean(dim=-1)
        elif self.sac_noise_action_limit_active:
            assert self.sac_noise_action_limit is not None
            noise_latent, logprob = sample_scaled_tanh_gaussian(
                actor_mean,
                actor_logstd,
                action_limit=self.sac_noise_action_limit,
                deterministic=deterministic,
            )
        else:
            noise_latent, logprob = self._module(self.actor).sample_from_mean_log_std(
                actor_mean,
                actor_logstd,
                deterministic=deterministic,
            )
        actor_mean_for_metrics = self._actor_mean_for_metrics(actor_mean)
        noise_latent = noise_latent[:, 0, :].float()

        if deterministic:
            entropy_estimate = torch.zeros_like(logprob)
        else:
            entropy_estimate = (-logprob).float()

        return (
            noise_latent,
            logprob.float(),
            entropy_estimate.float(),
            actor_mean_for_metrics.float(),
            actor_logstd.float(),
        )

    def _sac_initial_rollout_bypass_active(
        self,
        *,
        deterministic: bool,
        for_update: bool,
    ) -> bool:
        return bool(
            self.sac_initial_rollout_bypass
            and not deterministic
            and not for_update
            and self.total_sac_actor_updates == 0
        )

    def _actor_mean_for_metrics(self, actor_mean: torch.Tensor) -> torch.Tensor:
        if not self.sac_noise_action_limit_active:
            return actor_mean
        assert self.sac_noise_action_limit is not None
        return self.sac_noise_action_limit * torch.tanh(actor_mean)

    def _set_sac_noise_action_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError(f"SAC noise action epoch must be >= 0, got {epoch}")
        was_active = self.sac_noise_action_limit_active
        self.sac_noise_action_epoch = epoch
        self.sac_noise_action_limit_active = (
            self.sac_noise_action_limit is not None
            and epoch >= self.sac_noise_action_limit_start_epoch
        )
        if self.rank == 0 and self.sac_noise_action_limit_active != was_active:
            print(
                "[ray][dsrl_sac] noise action limit state changed "
                f"epoch={epoch + 1} active={self.sac_noise_action_limit_active} "
                f"limit={self.sac_noise_action_limit}",
                flush=True,
            )

    def _critic_forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.critic(states.to(self.device), actions.to(self.device))

    def _target_critic_forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.target_critic(states.to(self.device), actions.to(self.device))

    def _critic_action_from_latent(self, actions: torch.Tensor) -> torch.Tensor:
        return actions

    def _soft_update_target_critic(self) -> None:
        critic_module = (
            self.critic.module if hasattr(self.critic, "module") else self.critic
        )
        with torch.no_grad():
            for target_param, source_param in zip(
                self.target_critic.parameters(),
                critic_module.parameters(),
            ):
                target_param.data.mul_(1.0 - self.sac_target_tau)
                target_param.data.add_(source_param.data, alpha=self.sac_target_tau)

    def _reset_stream_iter_accumulators(self) -> None:
        self._stream_iter_metric_sums = {}
        self._stream_iter_actor_metric_sums = {}
        self._stream_iter_alpha_metric_sums = {}
        self._stream_iter_last_metrics = {}
        self._stream_iter_critic_updates = 0.0
        self._stream_iter_actor_updates = 0.0
        self._stream_iter_alpha_updates = 0.0
        self._stream_iter_global_new_chunks = 0.0
        self._stream_iter_local_new_chunks = 0.0
        self._stream_iter_update_events = 0.0
        self._stream_iter_not_ready_events = 0.0
        self._stream_iter_gpu_training_timings = []

    def _local_sac_replay_ready(self) -> bool:
        if self.sac_split_replay_enabled or isinstance(
            self.replay_buffer, UniformCompletedReplayBuffer
        ):
            return bool(self.replay_buffer.ready(self.local_minibatch_size))
        return len(self.replay_buffer) >= self.sac_min_replay_size

    def _global_sac_replay_ready(self) -> bool:
        local_ready = self._local_sac_replay_ready()
        if self.centralized_actor_learner:
            return local_ready
        global_ready = torch.tensor(
            1 if local_ready else 0,
            dtype=torch.int64,
            device=self.device,
        )
        dist.all_reduce(global_ready, op=dist.ReduceOp.MIN)
        return bool(int(global_ready.item()))

    def _sync_global_new_replay_chunks(self, local_new_chunks: int) -> int:
        new_chunks = torch.tensor(
            int(local_new_chunks),
            dtype=torch.int64,
            device=self.device,
        )
        dist.all_reduce(new_chunks, op=dist.ReduceOp.SUM)
        return int(new_chunks.item())

    def _record_stream_sac_metrics(self, sac_metrics: dict[str, float]) -> None:
        critic_updates = float(sac_metrics.get("critic_updates", 0.0))
        if critic_updates <= 0.0:
            return
        actor_updates = float(sac_metrics.get("actor_updates", 0.0))
        alpha_updates = float(sac_metrics.get("alpha_updates", 0.0))
        self._stream_iter_critic_updates += critic_updates
        self._stream_iter_actor_updates += actor_updates
        self._stream_iter_alpha_updates += alpha_updates
        for key, value in sac_metrics.items():
            if key in _STREAM_COUNTER_KEYS:
                continue
            if key in _STREAM_LAST_VALUE_KEYS:
                self._stream_iter_last_metrics[key] = float(value)
            elif key in _STREAM_ACTOR_AVG_KEYS:
                if actor_updates > 0.0:
                    self._stream_iter_actor_metric_sums[key] = (
                        self._stream_iter_actor_metric_sums.get(key, 0.0)
                        + float(value) * actor_updates
                    )
            elif key in _STREAM_ALPHA_AVG_KEYS:
                if alpha_updates > 0.0:
                    self._stream_iter_alpha_metric_sums[key] = (
                        self._stream_iter_alpha_metric_sums.get(key, 0.0)
                        + float(value) * alpha_updates
                    )
            else:
                self._stream_iter_metric_sums[key] = (
                    self._stream_iter_metric_sums.get(key, 0.0)
                    + float(value) * critic_updates
                )

    def _finalize_stream_sac_metrics(self) -> dict[str, float]:
        critic_updates = float(self._stream_iter_critic_updates)
        actor_updates = float(self._stream_iter_actor_updates)
        alpha_updates = float(self._stream_iter_alpha_updates)
        if critic_updates > 0.0:
            sac_metrics = {
                key: value / critic_updates
                for key, value in self._stream_iter_metric_sums.items()
            }
            if actor_updates > 0.0:
                sac_metrics.update(
                    {
                        key: value / actor_updates
                        for key, value in self._stream_iter_actor_metric_sums.items()
                    }
                )
            if alpha_updates > 0.0:
                sac_metrics.update(
                    {
                        key: value / alpha_updates
                        for key, value in self._stream_iter_alpha_metric_sums.items()
                    }
                )
            sac_metrics.update(self._stream_iter_last_metrics)
        else:
            sac_metrics = {
                "alpha": float(self._current_sac_alpha()),
                "actor_entropy": 0.0,
                "actor_entropy_closed_form": 0.0,
            }
        sac_metrics["critic_updates"] = critic_updates
        sac_metrics["actor_updates"] = actor_updates
        sac_metrics["alpha_updates"] = alpha_updates
        sac_metrics["stream_new_chunks"] = float(self._stream_iter_global_new_chunks)
        sac_metrics["stream_local_new_chunks"] = float(
            self._stream_iter_local_new_chunks
        )
        sac_metrics["stream_update_events"] = float(self._stream_iter_update_events)
        sac_metrics["stream_not_ready_events"] = float(
            self._stream_iter_not_ready_events
        )
        sac_metrics["stream_critic_update_budget"] = float(
            self.streaming_critic_update_budget
        )
        sac_metrics["stream_critic_update_index"] = float(
            self.streaming_critic_update_index
        )
        sac_metrics["total_sac_actor_updates"] = float(self.total_sac_actor_updates)
        sac_metrics["sac_initial_rollout_bypass_active"] = float(
            self._sac_initial_rollout_bypass_active(
                deterministic=False,
                for_update=False,
            )
        )
        sac_metrics["sac_noise_action_limit_active"] = float(
            self.sac_noise_action_limit_active
        )
        sac_metrics["sac_noise_action_limit"] = float(
            self.sac_noise_action_limit or 0.0
        )
        sac_metrics.update(
            self._gpu_training_time_metrics(self._stream_iter_gpu_training_timings)
        )
        return sac_metrics

    def _stream_completed_rollout_into_replay(
        self, transitions: list[Transition]
    ) -> None:
        local_new_chunks = int(
            self.replay_buffer.add_rollout(transitions, gamma=self.chunk_gamma)
        )
        global_new_chunks = self._sync_global_new_replay_chunks(local_new_chunks)
        self._stream_iter_local_new_chunks += float(local_new_chunks)
        self._stream_iter_global_new_chunks += float(global_new_chunks)
        if global_new_chunks <= 0:
            return

        self.streaming_critic_update_budget += (
            self.sac_utd_ratio
            * float(global_new_chunks)
            / float(self.global_minibatch_size)
        )
        planned_critic_updates = int(
            math.floor(self.streaming_critic_update_budget + 1e-9)
        )
        if planned_critic_updates <= 0:
            return
        if not self._global_sac_replay_ready():
            self._stream_iter_not_ready_events += 1.0
            return

        sac_metrics = self._run_sac_updates(planned_critic_updates)
        actual_critic_updates = float(sac_metrics.get("critic_updates", 0.0))
        if actual_critic_updates <= 0.0:
            self._stream_iter_not_ready_events += 1.0
            return
        self.streaming_critic_update_budget = max(
            0.0,
            self.streaming_critic_update_budget - actual_critic_updates,
        )
        self._stream_iter_update_events += 1.0
        self._record_stream_sac_metrics(sac_metrics)

    def _run_sac_updates(self, num_critic_updates: int) -> dict[str, float]:
        if num_critic_updates <= 0:
            return {}
        if not self._global_sac_replay_ready():
            return {}

        critic_metrics = {
            "critic_loss": 0.0,
            "critic_td_loss": 0.0,
            "critic_mc_aux_loss": 0.0,
            "q1_mean": 0.0,
            "q2_mean": 0.0,
            "target_q_mean": 0.0,
            "target_q_min": 0.0,
            "target_q_max": 0.0,
            "mc_return_valid_frac": 0.0,
            "mc_return_mean": 0.0,
            "mc_return_min": 0.0,
            "mc_return_max": 0.0,
            "critic_grad_norm": 0.0,
        }
        actor_metrics = {
            "actor_loss": 0.0,
            "actor_entropy": 0.0,
            "actor_entropy_closed_form": 0.0,
            "actor_logprob_mean": 0.0,
            "actor_q_mean": 0.0,
            "actor_grad_norm": 0.0,
        }
        alpha_metrics = {
            "alpha_loss": 0.0,
            "alpha_grad_norm": 0.0,
        }
        critic_updates = 0
        actor_updates = 0
        alpha_updates = 0

        for _ in range(int(num_critic_updates)):
            batch = self.replay_buffer.sample(self.local_minibatch_size)
            states = torch.stack([transition.state for transition in batch], dim=0).to(
                self.device
            )
            next_states = torch.stack(
                [transition.next_state for transition in batch], dim=0
            ).to(self.device)
            actor_observation = self._actor_observation_from_transitions(batch)
            next_actor_observation = self._actor_observation_from_transitions(
                batch,
                next_observation=True,
            )
            actions = torch.stack(
                [transition.action for transition in batch], dim=0
            ).to(self.device)
            rewards = torch.tensor(
                [float(transition.reward.item()) for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )
            mc_returns = torch.tensor(
                [float(transition.returns) for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )
            mc_return_mask = torch.tensor(
                [bool(transition.mc_return_valid) for transition in batch],
                dtype=torch.bool,
                device=self.device,
            )
            dones = torch.tensor(
                [1.0 if bool(transition.done.item()) else 0.0 for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )

            timing_start = self._start_gpu_training_timing()
            with torch.no_grad():
                next_actions, next_logprob, _, _, _ = self._sample_noise_policy(
                    next_actor_observation,
                    deterministic=False,
                    for_update=True,
                )
                next_critic_actions = self._critic_action_from_latent(next_actions)
                target_q1, target_q2 = self._target_critic_forward(
                    next_states, next_critic_actions
                )
                target = self._compute_sac_target(
                    rewards=rewards,
                    dones=dones,
                    next_q1=target_q1,
                    next_q2=target_q2,
                    next_logprob=next_logprob,
                    gamma=self.chunk_gamma,
                    alpha=self._current_sac_alpha(),
                    use_entropy_backup=not self.sac_value_no_entropy_backup,
                )

            critic_actions = self._critic_action_from_latent(actions)
            q1, q2 = self._critic_forward(states, critic_actions)
            critic_loss, td_loss, mc_aux_loss, mc_return_valid_frac = (
                self._compute_sac_critic_loss(
                    q1=q1,
                    q2=q2,
                    td_target=target,
                    mc_returns=mc_returns,
                    mc_return_mask=mc_return_mask,
                    mc_loss_weight=(
                        self.sac_td_mc_aux_loss_weight
                        if self.sac_td_mc_aux_enabled
                        else 0.0
                    ),
                )
            )
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.grad_clip
            )
            self.critic_optimizer.step()
            self._soft_update_target_critic()
            timing = self._finish_gpu_training_timing(timing_start)
            if timing is not None:
                self._stream_iter_gpu_training_timings.append(timing)

            mc_return_mean = 0.0
            mc_return_min = 0.0
            mc_return_max = 0.0
            if bool(torch.any(mc_return_mask).item()):
                valid_mc_returns = mc_returns[mc_return_mask]
                mc_return_mean = float(valid_mc_returns.detach().mean().item())
                mc_return_min = float(valid_mc_returns.detach().min().item())
                mc_return_max = float(valid_mc_returns.detach().max().item())
            critic_grad_norm = float(critic_grad_norm_tensor.item())

            critic_metrics["critic_loss"] += float(critic_loss.detach().item())
            critic_metrics["critic_td_loss"] += float(td_loss.detach().item())
            critic_metrics["critic_mc_aux_loss"] += float(mc_aux_loss.detach().item())
            critic_metrics["q1_mean"] += float(q1.detach().mean().item())
            critic_metrics["q2_mean"] += float(q2.detach().mean().item())
            critic_metrics["target_q_mean"] += float(target.detach().mean().item())
            critic_metrics["target_q_min"] += float(target.detach().min().item())
            critic_metrics["target_q_max"] += float(target.detach().max().item())
            critic_metrics["mc_return_valid_frac"] += float(
                mc_return_valid_frac.detach().item()
            )
            critic_metrics["mc_return_mean"] += mc_return_mean
            critic_metrics["mc_return_min"] += mc_return_min
            critic_metrics["mc_return_max"] += mc_return_max
            critic_metrics["critic_grad_norm"] += critic_grad_norm
            critic_updates += 1

            update_actor = (
                self.streaming_critic_update_index % self.sac_actor_update_interval == 0
            )
            self.streaming_critic_update_index += 1

            if update_actor:
                timing_start = self._start_gpu_training_timing()
                sampled_actions, logprob, entropy, _, actor_logstd = (
                    self._sample_noise_policy(
                        actor_observation,
                        deterministic=False,
                        for_update=True,
                    )
                )
                sampled_critic_actions = self._critic_action_from_latent(
                    sampled_actions
                )
                actor_q1, actor_q2 = self._critic_forward(
                    states, sampled_critic_actions
                )
                actor_loss = self._compute_sac_actor_loss(
                    q1=actor_q1,
                    q2=actor_q2,
                    logprob=logprob,
                    alpha=self._current_sac_alpha(),
                )

                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.grad_clip
                )
                self.actor_optimizer.step()
                self.total_sac_actor_updates += 1
                timing = self._finish_gpu_training_timing(timing_start)
                if timing is not None:
                    self._stream_iter_gpu_training_timings.append(timing)
                actor_grad_norm = float(actor_grad_norm_tensor.item())
                entropy_closed_form = self._compute_gaussian_closed_form_entropy(
                    actor_logstd.detach()
                )

                actor_metrics["actor_loss"] += float(actor_loss.detach().item())
                actor_metrics["actor_entropy"] += float(entropy.detach().mean().item())
                actor_metrics["actor_entropy_closed_form"] += float(
                    entropy_closed_form.detach().mean().item()
                )
                actor_metrics["actor_logprob_mean"] += float(
                    logprob.detach().mean().item()
                )
                actor_metrics["actor_q_mean"] += float(
                    torch.min(actor_q1, actor_q2).detach().mean().item()
                )
                actor_metrics["actor_grad_norm"] += actor_grad_norm
                actor_updates += 1

                if self.alpha_optimizer is not None:
                    timing_start = self._start_gpu_training_timing()
                    alpha_loss = self._compute_sac_alpha_loss(
                        entropy=entropy,
                        target_entropy=self.sac_target_entropy,
                        alpha=self.entropy_temp.compute_alpha(),
                    )
                    self.alpha_optimizer.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    assert self.entropy_temp is not None
                    if (
                        not self.centralized_actor_learner
                        and dist.is_available()
                        and dist.is_initialized()
                    ):
                        dist.all_reduce(
                            self.entropy_temp.base_alpha.grad, op=dist.ReduceOp.AVG
                        )
                    alpha_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                        self.entropy_temp.parameters(),
                        self.sac_alpha_clip_grad,
                    )
                    self.alpha_optimizer.step()
                    timing = self._finish_gpu_training_timing(timing_start)
                    if timing is not None:
                        self._stream_iter_gpu_training_timings.append(timing)
                    alpha_grad_norm = float(alpha_grad_norm_tensor.item())
                    alpha_metrics["alpha_loss"] += float(alpha_loss.detach().item())
                    alpha_metrics["alpha_grad_norm"] += alpha_grad_norm
                    alpha_updates += 1

        if critic_updates == 0:
            return {}

        reduced_metrics = {
            "critic_updates": float(critic_updates),
            "actor_updates": float(actor_updates),
            "alpha_updates": float(alpha_updates),
            "alpha": float(self._current_sac_alpha()),
            "total_sac_actor_updates": float(self.total_sac_actor_updates),
        }
        for key, value in critic_metrics.items():
            reduced_metrics[key] = value / float(critic_updates)
        actor_denom = float(max(actor_updates, 1))
        for key, value in actor_metrics.items():
            reduced_metrics[key] = value / actor_denom
        alpha_denom = float(max(alpha_updates, 1))
        for key, value in alpha_metrics.items():
            reduced_metrics[key] = value / alpha_denom
        return self._reduce_update_metrics(reduced_metrics)

    def _on_rollout_start(self, *, mode: str) -> None:
        if mode == "train":
            self._reset_stream_iter_accumulators()

    def _on_rollout_chunk_transitions(
        self,
        *,
        mode: str,
        transitions: list[Transition],
    ) -> None:
        if mode == "train":
            self._stream_completed_rollout_into_replay(transitions)

    def _save_checkpoint(self, *, iter_idx: int, save_reason: str) -> None:
        global_step = int(iter_idx) + 1
        checkpoint_dir = self._checkpoint_dir(global_step)
        if self._existing_checkpoint_is_committed(
            checkpoint_dir,
            log_prefix="[ray][dsrl_sac][checkpoint]",
        ):
            return
        discarded_pending_transitions = self._prepare_checkpoint_boundary()
        rng_state = capture_rng_state(self.device)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        actor_module = (
            self.actor.module if hasattr(self.actor, "module") else self.actor
        )
        critic_module = (
            self.critic.module if hasattr(self.critic, "module") else self.critic
        )

        payload: dict[str, Any] = {
            "metadata": {
                "algorithm": self.checkpoint_algorithm,
                "dsrl_model_variant": self.dsrl_model_variant,
                "global_step": global_step,
                "saved_iter_idx": int(iter_idx),
                "next_iter_idx": global_step,
                "save_reason": str(save_reason),
                "save_interval": int(self.save_interval),
                "max_iters": int(self.max_iters),
                "world_size": int(self.world_size),
                "rank": int(self.rank),
                "task_suite_name": self.task_suite_name,
                "task_id": self.task_id,
                "config_signature": self.checkpoint_config_signature,
                "config_identity": self.checkpoint_config_identity,
                "attempt_id": self.attempt_id,
                "train_global_num_envs": int(self.train_global_num_envs),
                "eval_global_num_envs": int(self.eval_global_num_envs),
                "num_execute_steps": int(self.num_execute_steps),
                "train_chunks_per_iter": int(self.train_chunks_per_iter),
                "train_global_transitions_per_iter": int(
                    self.train_global_transitions_per_iter
                ),
                "replay_size": int(len(self.replay_buffer)),
                "discarded_pending_transitions": int(discarded_pending_transitions),
                "environment_boundary": "reset",
                "sac_critic_layer_norm": bool(self.sac_critic_layer_norm),
                "sac_alpha": float(self.sac_alpha),
                "sac_target_tau": float(self.sac_target_tau),
                "sac_value_no_entropy_backup": bool(self.sac_value_no_entropy_backup),
                "sac_noise_action_limit": self.sac_noise_action_limit,
                "sac_noise_action_limit_start_epoch": int(
                    self.sac_noise_action_limit_start_epoch
                ),
                "sac_initial_rollout_bypass": bool(self.sac_initial_rollout_bypass),
                "sac_td_mc_aux_enabled": bool(self.sac_td_mc_aux_enabled),
                "sac_td_mc_aux_loss_weight": float(self.sac_td_mc_aux_loss_weight),
                "sac_split_replay_enabled": bool(self.sac_split_replay_enabled),
                "success_replay_capacity": int(self.success_replay_capacity),
                "failure_replay_capacity": int(self.failure_replay_capacity),
                "sac_split_success_sample_ratio": float(
                    self.sac_split_success_sample_ratio
                ),
                "streaming_critic_update_budget": float(
                    self.streaming_critic_update_budget
                ),
                "streaming_critic_update_index": int(
                    self.streaming_critic_update_index
                ),
                "total_sac_actor_updates": int(self.total_sac_actor_updates),
            },
            "actor_state_dict": actor_module.state_dict(),
            "critic_state_dict": critic_module.state_dict(),
            "target_critic_state_dict": self.target_critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "entropy_temp_state_dict": (
                self.entropy_temp.state_dict()
                if self.entropy_temp is not None
                else None
            ),
            "alpha_optimizer_state_dict": (
                self.alpha_optimizer.state_dict()
                if self.alpha_optimizer is not None
                else None
            ),
            "replay_state_dict": self.replay_buffer.state_dict(),
            "gpu_training_time_semantics": GPU_TRAINING_TIME_SEMANTICS,
            "gpu_training_time_cumulative_sec": float(
                self.gpu_training_time_cumulative_sec
            ),
            "environment_state": self._checkpoint_environment_state_dict(),
            "rng_state": rng_state,
        }

        committed = self._atomic_commit_checkpoint(
            checkpoint_dir=checkpoint_dir,
            payload=payload,
            log_prefix="[ray][dsrl_sac][checkpoint]",
        )
        if self.rank == 0 and committed:
            print(
                (
                    "[ray][dsrl_sac][checkpoint] saved checkpoint "
                    f"dir={checkpoint_dir} global_step={global_step} "
                    f"iter={iter_idx} save_reason={save_reason}"
                ),
                flush=True,
            )
