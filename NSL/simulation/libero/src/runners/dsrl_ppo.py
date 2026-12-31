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

import json
import os
from pathlib import Path
from typing import Any, Iterator, TypeVar

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel

from src.envs.libero.libero_env_ray import LiberoEnvRayParallel
from src.models.embodiment.modules.gaussian_policy import (
    GaussianPolicy as SquashedGaussianPolicy,
)
from src.runners.dsrl_base import (
    GPU_TRAINING_TIME_SEMANTICS,
    ActorObservation,
    GpuTrainingTiming,
    LiberoDSRLBaseRunner,
    _round_nonnegative_count,
)
from src.runners.dsrl_replay import (
    CompletedTrajectoryReplayBuffer,
    ReplayBuffer,
    SuccessFailureReplayBuffer,
    Transition,
    UniformCompletedReplayBuffer,
    resolve_replay_capacity,
)
from src.runners.dsrl_value import (
    DSRLDistributionalValueNet,
    DSRLScalarValueNet,
    compute_value_loss,
    predict_values,
)
from src.utils.dsrl_checkpoint import (
    capture_rng_state,
    restore_rng_state,
    validate_rank_payload_metadata,
)

PPO_SPLIT_REPLAY = "split_replay"
PPO_FRESH_ON_POLICY = "fresh_on_policy"
PPO_TRAINING_MODES = frozenset({PPO_SPLIT_REPLAY, PPO_FRESH_ON_POLICY})

_BatchItem = TypeVar("_BatchItem")


def iter_shuffled_minibatches(
    entries: list[_BatchItem],
    *,
    batch_size: int,
    epochs: int,
) -> Iterator[list[_BatchItem]]:
    if not entries:
        raise ValueError("entries must not be empty")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")
    for _ in range(epochs):
        permutation = np.random.permutation(len(entries))
        for begin in range(0, len(entries), batch_size):
            indices = permutation[begin : begin + batch_size]
            yield [entries[int(index)] for index in indices]


def compute_initial_gaussian_reference_kl(
    actor_mean: torch.Tensor,
    actor_logstd: torch.Tensor,
    *,
    reference_logstd: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-dimension KL(current Gaussian || initial Gaussian)."""
    if actor_mean.shape != actor_logstd.shape:
        raise ValueError(
            "actor_mean and actor_logstd must have equal shapes, got "
            f"{tuple(actor_mean.shape)} and {tuple(actor_logstd.shape)}"
        )
    if actor_mean.numel() == 0:
        raise ValueError("Reference KL requires a non-empty actor batch")

    reference_logstd_tensor = actor_logstd.new_tensor(float(reference_logstd))
    reference_variance = torch.exp(2.0 * reference_logstd_tensor)
    variance_ratio = torch.exp(2.0 * (actor_logstd - reference_logstd_tensor))
    mean_term = 0.5 * actor_mean.square() / reference_variance
    std_term = reference_logstd_tensor - actor_logstd + 0.5 * variance_ratio - 0.5
    mean_kl = mean_term.mean()
    std_kl = std_term.mean()
    return mean_kl + std_kl, mean_kl, std_kl


class LiberoDSRLPPOTrainer(LiberoDSRLBaseRunner):
    """Noise-space PPO runner with explicit replay or fresh on-policy updates."""

    def _create_split_replay_buffer(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        success_sample_ratio: float,
    ) -> SuccessFailureReplayBuffer:
        return SuccessFailureReplayBuffer(
            success_capacity=success_capacity,
            failure_capacity=failure_capacity,
            num_envs=self.train_envs_per_device,
            success_sample_ratio=success_sample_ratio,
            verbose=self.rank == 0,
        )

    def __init__(self, cfg: DictConfig):
        self._bind_egl_device_for_ray_rank()
        super().__init__(cfg)

        self._initialize_ppo_training_state(cfg)
        self.policy_noise_eps = float(cfg.actor.model.policy_noise_eps)
        self.policy_noise_scale = float(cfg.actor.model.policy_noise_scale)
        self.policy_noise_bias = float(cfg.actor.model.policy_noise_bias)
        if self.uses_actor_pixels and (
            self.policy_noise_scale != 1.0 or self.policy_noise_bias != 0.0
        ):
            raise ValueError(
                "real_robot_aligned PPO consumes Gaussian noise directly and requires "
                "policy_noise_scale=1.0 and policy_noise_bias=0.0"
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

        self.ppo_split_replay_enabled = self.ppo_training_mode == PPO_SPLIT_REPLAY
        self.success_replay_capacity = 0
        self.failure_replay_capacity = 0
        self.success_sample_ratio = 0.0
        if self.ppo_split_replay_enabled:
            if cfg.algorithm.get("split_replay", None) is None:
                raise ValueError(
                    "ppo_training_mode=split_replay requires algorithm.split_replay"
                )
            split_replay_cfg = cfg.algorithm.split_replay
            self.success_replay_capacity_in_iters = float(
                split_replay_cfg.success_capacity_in_iters
            )
            self.failure_replay_capacity_in_iters = float(
                split_replay_cfg.failure_capacity_in_iters
            )
            self.success_sample_ratio = float(split_replay_cfg.success_sample_ratio)

            if self.success_replay_capacity_in_iters <= 0.0:
                raise ValueError(
                    "algorithm.split_replay.success_capacity_in_iters must be > 0, "
                    f"got {self.success_replay_capacity_in_iters}"
                )
            if self.failure_replay_capacity_in_iters <= 0.0:
                raise ValueError(
                    "algorithm.split_replay.failure_capacity_in_iters must be > 0, "
                    f"got {self.failure_replay_capacity_in_iters}"
                )
            if not (0.0 < self.success_sample_ratio < 1.0):
                raise ValueError(
                    "algorithm.split_replay.success_sample_ratio must be in (0, 1), "
                    f"got {self.success_sample_ratio}"
                )

            self.success_replay_capacity = self._resolve_split_replay_capacity(
                self.success_replay_capacity_in_iters
            )
            self.failure_replay_capacity = self._resolve_split_replay_capacity(
                self.failure_replay_capacity_in_iters
            )
            self.replay_capacity = (
                self.success_replay_capacity + self.failure_replay_capacity
            )
            self.replay_buffer = self._create_split_replay_buffer(
                success_capacity=self.success_replay_capacity,
                failure_capacity=self.failure_replay_capacity,
                success_sample_ratio=self.success_sample_ratio,
            )
            if isinstance(self.replay_buffer, UniformCompletedReplayBuffer):
                self.ppo_split_replay_enabled = False
            else:
                self.replay_buffer.balanced_batch_sizes(self.local_minibatch_size)

        self._configure_checkpoint_identity("dsrl_ppo")
        self.resume_dir = self._resolve_ppo_resume_dir(
            cfg.runner.get("resume_dir", None)
        )
        self.start_iter_idx = 0
        self._resume_initialized = False

        # Restore only after the final Ray environments and split replay have
        # been constructed so setup-time randomness does not advance restored RNG.
        self._initialize_ppo_resume()

        if self.rank == 0:
            print(
                "[noray][dsrl] rollout backend switched to ray "
                f"(train_local_envs={self.train_envs_per_device})",
                flush=True,
            )
            replay_summary: dict[str, Any] = {
                "dsrl_model_variant": self.dsrl_model_variant,
                "state_dim": self.state_dim,
                "ppo_training_mode": self.ppo_training_mode,
                "ppo_logprob_reduction": self.ppo_logprob_reduction,
                "ppo_update_epochs": self.ppo_update_epochs,
                "split_replay_enabled": self.ppo_split_replay_enabled,
                "replay_capacity": self.replay_capacity,
                "local_minibatch_size": self.local_minibatch_size,
                "policy_noise_eps": self.policy_noise_eps,
                "policy_noise_scale": self.policy_noise_scale,
                "policy_noise_bias": self.policy_noise_bias,
                "entropy_coef": self.entropy_coef,
                "reference_kl_coef": self.reference_kl_coef,
                "reference_actor_logstd": self.reference_actor_logstd,
                "resume_dir": str(self.resume_dir)
                if self.resume_dir is not None
                else "",
                "start_iter_idx": self.start_iter_idx,
            }
            if self.ppo_split_replay_enabled:
                replay_summary.update(
                    {
                        "success_replay_capacity_in_iters": self.success_replay_capacity_in_iters,
                        "failure_replay_capacity_in_iters": self.failure_replay_capacity_in_iters,
                        "success_replay_capacity": self.success_replay_capacity,
                        "failure_replay_capacity": self.failure_replay_capacity,
                        "success_sample_ratio": self.success_sample_ratio,
                    }
                )
            print(
                f"[noray][dsrl][replay] {json.dumps(replay_summary, sort_keys=True)}",
                flush=True,
            )

    def _initialize_ppo_training_state(self, cfg: DictConfig) -> None:
        self.ppo_training_mode = str(
            cfg.algorithm.get("ppo_training_mode", PPO_SPLIT_REPLAY)
        ).lower()
        if self.ppo_training_mode not in PPO_TRAINING_MODES:
            raise ValueError(
                "algorithm.ppo_training_mode must be one of "
                f"{sorted(PPO_TRAINING_MODES)}, got {self.ppo_training_mode!r}"
            )
        self.ppo_logprob_reduction = cfg.algorithm.get("ppo_logprob_reduction", "joint")
        if self.ppo_logprob_reduction != "joint":
            raise ValueError("NSL-PPO requires joint log probabilities")
        if self.ppo_training_mode == PPO_FRESH_ON_POLICY:
            if not self.centralized_actor_learner:
                raise ValueError(
                    "fresh_on_policy PPO requires the centralized multitask "
                    "actor-learner runner"
                )
            self.ppo_update_epochs = int(cfg.algorithm.ppo_update_epochs)
            if self.ppo_update_epochs <= 0:
                raise ValueError(
                    "algorithm.ppo_update_epochs must be > 0 for fresh_on_policy, "
                    f"got {self.ppo_update_epochs}"
                )
            for inactive_field in (
                "actor_update_ratio",
                "additional_value_update_ratio",
                "split_replay",
            ):
                if cfg.algorithm.get(inactive_field, None) is not None:
                    raise ValueError(
                        f"algorithm.{inactive_field} is incompatible with "
                        "ppo_training_mode=fresh_on_policy"
                    )
            self.actor_updates_per_iter = 0
            self.additional_value_updates_per_iter = 0
        else:
            if cfg.algorithm.get("ppo_update_epochs", None) is not None:
                raise ValueError(
                    "algorithm.ppo_update_epochs is only valid for "
                    "ppo_training_mode=fresh_on_policy"
                )
            self.ppo_update_epochs = 0
            self.actor_update_ratio = float(cfg.algorithm.actor_update_ratio)
            self.additional_value_update_ratio = float(
                cfg.algorithm.additional_value_update_ratio
            )
            if self.actor_update_ratio <= 0.0:
                raise ValueError(
                    "algorithm.actor_update_ratio must be > 0, "
                    f"got {self.actor_update_ratio}"
                )
            if self.additional_value_update_ratio < 0.0:
                raise ValueError(
                    "algorithm.additional_value_update_ratio must be >= 0, "
                    f"got {self.additional_value_update_ratio}"
                )

        self.dsrl_value_num_layers = int(cfg.actor.model.dsrl_value_num_layers)
        if self.dsrl_value_num_layers <= 0:
            raise ValueError(
                "actor.model.dsrl_value_num_layers must be > 0, "
                f"got {self.dsrl_value_num_layers}"
            )
        self.dsrl_value_head_type = str(
            cfg.actor.model.get("dsrl_value_head_type", "scalar")
        ).lower()
        self.dsrl_value_v_min = float(cfg.actor.model.get("dsrl_value_v_min", 0.0))
        self.dsrl_value_v_max = float(cfg.actor.model.get("dsrl_value_v_max", 1.0))
        self.dsrl_value_n_bins = int(cfg.actor.model.get("dsrl_value_n_bins", 16))

        actor_log_std_init = float(cfg.actor.model.get("init_actor_logstd", 0.0))
        self.reference_actor_logstd = (
            0.0 if self.uses_actor_pixels else min(max(actor_log_std_init, -20.0), 2.0)
        )
        self.actor = self._build_actor_policy(
            state_dim=self.state_dim,
            actor_output_dim=self.dsrl_actor_output_dim,
            actor_hidden_dims=self.dsrl_actor_hidden_dims,
            actor_log_std_init=actor_log_std_init,
        )
        if self.dsrl_value_head_type == "scalar":
            self.value_net = DSRLScalarValueNet(
                self.state_dim,
                hidden_dim=self.dsrl_hidden_dim,
                num_layers=self.dsrl_value_num_layers,
            )
        elif self.dsrl_value_head_type == "distributional":
            self.value_net = DSRLDistributionalValueNet(
                self.state_dim,
                hidden_dim=self.dsrl_hidden_dim,
                num_layers=self.dsrl_value_num_layers,
                v_min=self.dsrl_value_v_min,
                v_max=self.dsrl_value_v_max,
                n_bins=self.dsrl_value_n_bins,
            )
        else:
            raise ValueError(
                "actor.model.dsrl_value_head_type must be either 'scalar' or "
                f"'distributional', got {self.dsrl_value_head_type}"
            )

        self.actor.to(self.device)
        self.value_net.to(self.device)
        ddp_kwargs: dict[str, Any] = {}
        if self.device.type == "cuda":
            ddp_kwargs["device_ids"] = [self.local_rank]
            ddp_kwargs["output_device"] = self.local_rank
        if not self.centralized_actor_learner:
            self.actor = DistributedDataParallel(self.actor, **ddp_kwargs)
            self.value_net = DistributedDataParallel(self.value_net, **ddp_kwargs)

        self.actor_lr = float(cfg.actor.optim.dsrl_actor_lr)
        self.value_lr = float(cfg.actor.optim.dsrl_value_lr)
        optimizer_kwargs = {
            "betas": (
                float(cfg.actor.optim.adam_beta1),
                float(cfg.actor.optim.adam_beta2),
            ),
            "eps": float(cfg.actor.optim.adam_eps),
            "weight_decay": float(cfg.actor.optim.weight_decay),
        }
        self.actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=self.actor_lr,
            **optimizer_kwargs,
        )
        self.value_optimizer = torch.optim.AdamW(
            self.value_net.parameters(),
            lr=self.value_lr,
            **optimizer_kwargs,
        )

        self.gae_lambda = float(cfg.algorithm.gae_lambda)
        self.ppo_clip = float(cfg.algorithm.dsrl_ppo_clip)
        self.max_log_ratio = float(cfg.algorithm.dsrl_max_log_ratio)
        self.entropy_coef = float(cfg.algorithm.dsrl_entropy_coef)
        self.reference_kl_coef = float(cfg.algorithm.get("dsrl_reference_kl_coef", 0.0))
        if self.entropy_coef < 0.0:
            raise ValueError(
                f"algorithm.dsrl_entropy_coef must be >= 0, got {self.entropy_coef}"
            )
        if self.reference_kl_coef < 0.0:
            raise ValueError(
                "algorithm.dsrl_reference_kl_coef must be >= 0, "
                f"got {self.reference_kl_coef}"
            )
        self.global_minibatch_size = int(cfg.algorithm.dsrl_minibatch_size)
        self.do_adv_norm = bool(cfg.algorithm.get("do_adv_norm", True))
        self.adv_norm_eps = float(cfg.algorithm.get("adv_norm_eps", 1.0e-8))
        self.advantage_clip = float(cfg.algorithm.get("advantage_clip", 3.0))
        if self.adv_norm_eps <= 0.0:
            raise ValueError(
                f"algorithm.adv_norm_eps must be > 0, got {self.adv_norm_eps}"
            )
        if self.advantage_clip <= 0.0:
            raise ValueError(
                f"algorithm.advantage_clip must be > 0, got {self.advantage_clip}"
            )
        if self.global_minibatch_size <= 0:
            raise ValueError(
                "algorithm.dsrl_minibatch_size must be > 0, "
                f"got {self.global_minibatch_size}"
            )
        if (
            not self.centralized_actor_learner
            and self.global_minibatch_size % self.world_size != 0
        ):
            raise ValueError(
                "algorithm.dsrl_minibatch_size is interpreted as a global PPO "
                f"minibatch and must be divisible by world_size={self.world_size}, "
                f"got {self.global_minibatch_size}"
            )
        self.local_minibatch_size = (
            self.global_minibatch_size
            if self.centralized_actor_learner
            else self.global_minibatch_size // self.world_size
        )

        if self.ppo_training_mode == PPO_SPLIT_REPLAY:
            self.actor_updates_per_iter_float = (
                self.actor_update_ratio
                * float(self.train_global_transitions_per_iter)
                / float(self.global_minibatch_size)
            )
            self.additional_value_updates_per_iter_float = (
                self.additional_value_update_ratio
                * float(self.train_global_transitions_per_iter)
                / float(self.global_minibatch_size)
            )
            self.actor_updates_per_iter = _round_nonnegative_count(
                self.actor_updates_per_iter_float,
                name="actor_updates_per_iter",
                min_count=1,
            )
            self.additional_value_updates_per_iter = _round_nonnegative_count(
                self.additional_value_updates_per_iter_float,
                name="additional_value_updates_per_iter",
                min_count=0,
            )
            self.critic_total_updates_per_iter = (
                self.actor_updates_per_iter + self.additional_value_updates_per_iter
            )
            self.actor_sample_draws_per_iter = (
                self.actor_updates_per_iter * self.global_minibatch_size
            )
            self.additional_value_sample_draws_per_iter = (
                self.additional_value_updates_per_iter * self.global_minibatch_size
            )
            self.critic_total_sample_draws_per_iter = (
                self.critic_total_updates_per_iter * self.global_minibatch_size
            )
            self.actor_update_ratio_achieved = float(
                self.actor_sample_draws_per_iter
            ) / float(self.train_global_transitions_per_iter)
            self.additional_value_update_ratio_achieved = float(
                self.additional_value_sample_draws_per_iter
            ) / float(self.train_global_transitions_per_iter)
            self.critic_total_update_ratio_achieved = float(
                self.critic_total_sample_draws_per_iter
            ) / float(self.train_global_transitions_per_iter)

        self.replay_capacity_in_iters = float(
            cfg.algorithm.dsrl_replay_buffer_capacity_in_iters
        )
        if self.replay_capacity_in_iters <= 0.0:
            raise ValueError(
                "algorithm.dsrl_replay_buffer_capacity_in_iters must be > 0, "
                f"got {self.replay_capacity_in_iters}"
            )
        self.replay_capacity = self._resolve_split_replay_capacity(
            self.replay_capacity_in_iters
        )
        self._ref_value_running_mean = 0.0
        self._ref_value_count = 0
        replay_class = (
            CompletedTrajectoryReplayBuffer
            if self.ppo_training_mode == PPO_FRESH_ON_POLICY
            else ReplayBuffer
        )
        self.replay_buffer = replay_class(
            capacity=self.replay_capacity,
            num_envs=self.train_envs_per_device,
            verbose=self.rank == 0,
        )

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

    def _build_actor_policy(
        self,
        *,
        state_dim: int,
        actor_output_dim: int,
        actor_hidden_dims: tuple[int, ...],
        actor_log_std_init: float,
    ) -> torch.nn.Module:
        if getattr(self, "uses_actor_pixels", False):
            return self._build_real_robot_aligned_actor()
        return SquashedGaussianPolicy(
            input_dim=state_dim,
            output_dim=actor_output_dim,
            hidden_dims=actor_hidden_dims,
            log_std_init=actor_log_std_init,
            action_horizon=1,
        )

    def _build_ray_env(self, env_cfg):
        return LiberoEnvRayParallel(
            cfg=env_cfg,
            num_envs=int(env_cfg.total_num_envs),
            seed_offset=self.rank,
            total_num_processes=self.world_size,
            worker_info=None,
        )

    def _resolve_split_replay_capacity(self, capacity_in_iters: float) -> int:
        return resolve_replay_capacity(
            local_transitions_per_iter=self.train_local_transitions_per_iter,
            num_envs=self.train_envs_per_device,
            capacity_in_iters=capacity_in_iters,
        )

    def _resolve_ppo_resume_dir(self, raw_resume_dir: Any) -> Path | None:
        return self._resolve_dsrl_resume_dir(
            raw_resume_dir,
            algorithm_label="DSRL-PPO",
        )

    def _initialize_ppo_resume(self) -> None:
        if self._resume_initialized:
            raise RuntimeError("PPO resume has already been initialized")
        if self.resume_dir is not None:
            self.start_iter_idx = self._load_ppo_checkpoint(self.resume_dir)
        self._validate_resume_boundary(self.start_iter_idx)
        self._resume_initialized = True
        if self.rank == 0 and self.resume_dir is not None:
            print(
                "[noray][dsrl][resume] start_iter_idx="
                f"{self.start_iter_idx} resume_dir={self.resume_dir}",
                flush=True,
            )

    def _load_ppo_checkpoint(self, checkpoint_dir: Path) -> int:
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
        value_state_dict = payload.get("value_state_dict")
        actor_optimizer_state_dict = payload.get("actor_optimizer_state_dict")
        value_optimizer_state_dict = payload.get("value_optimizer_state_dict")
        if actor_state_dict is None:
            raise KeyError(f"actor_state_dict missing in {checkpoint_path}")
        if value_state_dict is None:
            raise KeyError(f"value_state_dict missing in {checkpoint_path}")
        if actor_optimizer_state_dict is None:
            raise KeyError(f"actor_optimizer_state_dict missing in {checkpoint_path}")
        if value_optimizer_state_dict is None:
            raise KeyError(f"value_optimizer_state_dict missing in {checkpoint_path}")

        actor_module = (
            self.actor.module if hasattr(self.actor, "module") else self.actor
        )
        value_module = (
            self.value_net.module
            if hasattr(self.value_net, "module")
            else self.value_net
        )
        actor_module.load_state_dict(actor_state_dict)
        value_module.load_state_dict(value_state_dict)
        self.actor_optimizer.load_state_dict(actor_optimizer_state_dict)
        self.value_optimizer.load_state_dict(value_optimizer_state_dict)

        replay_state_dict = payload.get("replay_state_dict")
        if replay_state_dict is None:
            raise KeyError(f"replay_state_dict missing in {checkpoint_path}")
        self.replay_buffer.load_state_dict(replay_state_dict)
        if "ref_value_running_mean" not in payload or "ref_value_count" not in payload:
            raise KeyError(f"reference value statistics missing in {checkpoint_path}")
        self._ref_value_running_mean = float(payload["ref_value_running_mean"])
        self._ref_value_count = int(payload["ref_value_count"])
        self._restore_checkpoint_boundary(payload.get("environment_state"))
        gpu_training_time_restored = self._restore_gpu_training_time_from_checkpoint(
            payload,
            checkpoint_path=checkpoint_path,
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
                "[noray][dsrl][resume] loaded checkpoint "
                f"dir={checkpoint_dir} next_iter_idx={next_iter_idx} "
                f"rng_restored={rng_restored} replay_restored=True "
                f"gpu_training_time_restored={gpu_training_time_restored} "
                "environment_boundary_restored=True live_simulator_restored=False",
                flush=True,
            )
        return next_iter_idx

    def _save_checkpoint(self, *, iter_idx: int, save_reason: str) -> None:
        global_step = int(iter_idx) + 1
        checkpoint_dir = self._checkpoint_dir(global_step)
        if self._existing_checkpoint_is_committed(
            checkpoint_dir,
            log_prefix="[noray][dsrl][checkpoint]",
        ):
            return
        discarded_pending_transitions = self._prepare_checkpoint_boundary()
        rng_state = capture_rng_state(self.device)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        actor_module = (
            self.actor.module if hasattr(self.actor, "module") else self.actor
        )
        value_module = (
            self.value_net.module
            if hasattr(self.value_net, "module")
            else self.value_net
        )
        payload: dict[str, Any] = {
            "metadata": {
                "algorithm": "dsrl_ppo",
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
                "value_head_type": str(self.dsrl_value_head_type),
                "replay_size": int(len(self.replay_buffer)),
                "discarded_pending_transitions": int(discarded_pending_transitions),
                "environment_boundary": "reset",
            },
            "actor_state_dict": actor_module.state_dict(),
            "value_state_dict": value_module.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "value_optimizer_state_dict": self.value_optimizer.state_dict(),
            "replay_state_dict": self.replay_buffer.state_dict(),
            "ref_value_running_mean": float(self._ref_value_running_mean),
            "ref_value_count": int(self._ref_value_count),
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
            log_prefix="[noray][dsrl][checkpoint]",
        )
        if committed and self.rank == 0:
            print(
                (
                    "[noray][dsrl][checkpoint] saved checkpoint "
                    f"dir={checkpoint_dir} global_step={global_step} "
                    f"iter={iter_idx} save_reason={save_reason}"
                ),
                flush=True,
            )

    def _sample_noise_policy(
        self, observation: ActorObservation, deterministic: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.actor(observation)
        actor_mean = distribution.mean
        actor_logstd = torch.log(distribution.stddev)
        noise, logprob = self._module(self.actor).sample_from_mean_log_std(
            actor_mean,
            actor_logstd,
            deterministic=deterministic,
        )
        noise = noise[:, 0, :].float()
        # Actor sampling returns a per-dimension mean log-probability.
        logprob = logprob * noise.shape[-1]
        entropy = torch.zeros_like(logprob)
        if not deterministic:
            action_dim = float(max(int(noise.shape[-1]), 1))
            if self.uses_actor_pixels:
                entropy = distribution.entropy() / action_dim
            else:
                entropy = distribution.base_dist.entropy() / action_dim
        return (
            noise,
            logprob.float(),
            entropy.float(),
            actor_mean.float(),
            actor_logstd.float(),
        )

    def _evaluate_actions_ddp(
        self,
        observation: ActorObservation,
        actions: torch.Tensor,
        average_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if actions.dim() == 3:
            actions = actions[:, 0, :]

        distribution = self.actor(observation)
        action_dim = float(max(int(actions.shape[-1]), 1))

        log_prob = distribution.log_prob(actions)
        if self.uses_actor_pixels:
            entropy = distribution.entropy()
        else:
            entropy = distribution.base_dist.entropy()
        if average_entropy:
            entropy = entropy / action_dim
        return (
            log_prob.float(),
            entropy.float(),
            distribution.mean.float(),
            torch.log(distribution.stddev).float(),
        )

    def _noise_to_policy_noise(self, noise_latent: torch.Tensor) -> torch.Tensor:
        if self.uses_actor_pixels:
            return super()._noise_to_policy_noise(noise_latent)
        latent = torch.clamp(
            noise_latent, -1.0 + self.policy_noise_eps, 1.0 - self.policy_noise_eps
        )
        gaussian_like = torch.atanh(latent)
        scaled = gaussian_like * self.policy_noise_scale + self.policy_noise_bias
        return super()._noise_to_policy_noise(scaled)

    def _iter_additional_value_batches(self) -> Iterator[list[Transition]]:
        if self.ppo_training_mode == PPO_FRESH_ON_POLICY:
            return
        for _ in range(self.additional_value_updates_per_iter):
            yield self.replay_buffer.sample(self.local_minibatch_size)

    def _iter_actor_batches(self) -> Iterator[list[Transition]]:
        if self.ppo_training_mode == PPO_FRESH_ON_POLICY:
            entries = self.replay_buffer.effective_entries()
            yield from iter_shuffled_minibatches(
                entries,
                batch_size=self.local_minibatch_size,
                epochs=self.ppo_update_epochs,
            )
            return
        for _ in range(self.actor_updates_per_iter):
            yield self.replay_buffer.sample(self.local_minibatch_size)

    def _run_ppo_epoch(self) -> dict[str, float]:
        gpu_timings: list[GpuTrainingTiming] = []
        effective_count = self.replay_buffer.prepare_gae_targets(
            value_model=self.value_net,
            device=self.device,
            gamma=self.chunk_gamma,
            gae_lambda=self.gae_lambda,
            do_adv_norm=self.do_adv_norm,
            adv_norm_eps=self.adv_norm_eps,
            advantage_clip=self.advantage_clip,
            gpu_timings=gpu_timings,
        )

        if self.centralized_actor_learner:
            if effective_count <= 0:
                return {}
        else:
            global_ready = torch.tensor(
                1 if effective_count > 0 else 0,
                dtype=torch.int64,
                device=self.device,
            )
            dist.all_reduce(global_ready, op=dist.ReduceOp.MIN)
            if int(global_ready.item()) == 0:
                return {}

        metrics_acc = {
            "ppo_loss": 0.0,
            "actor_loss": 0.0,
            "entropy_loss": 0.0,
            "reference_kl": 0.0,
            "reference_kl_mean_term": 0.0,
            "reference_kl_std_term": 0.0,
            "reference_kl_loss": 0.0,
            "approx_kl": 0.0,
            "value_loss": 0.0,
            "value_mse": 0.0,
            "ref_value_loss": 0.0,
            "entropy": 0.0,
            "ratio": 0.0,
            "ratio_std": 0.0,
            "log_ratio_mean": 0.0,
            "old_logprob_mean": 0.0,
            "new_logprob_mean": 0.0,
            "clip_fraction": 0.0,
            "advantage_raw_mean": 0.0,
            "advantage_raw_std": 0.0,
            "advantage_raw_abs_mean": 0.0,
            "advantage_raw_min": 0.0,
            "advantage_raw_max": 0.0,
            "advantage_pos_frac": 0.0,
            "advantage_mean": 0.0,
            "advantage_std": 0.0,
            "advantage_abs_mean": 0.0,
            "actor_grad_norm": 0.0,
            "value_grad_norm": 0.0,
            "value_pred_mean": 0.0,
            "value_pred_min": 0.0,
            "value_pred_max": 0.0,
            "value_target_mean": 0.0,
            "value_target_min": 0.0,
            "value_target_max": 0.0,
            "value_target_oob_frac": 0.0,
        }
        first_update_metrics = {
            "ratio_update0": 0.0,
            "ratio_update0_abs_delta_from_1": 0.0,
            "clip_fraction_update0": 0.0,
        }
        if self.dsrl_value_head_type == "distributional":
            metrics_acc["value_ce_loss"] = 0.0

        additional_value_updates = 0
        for batch in self._iter_additional_value_batches():
            states = torch.stack([transition.state for transition in batch], dim=0).to(
                self.device
            )
            returns = torch.tensor(
                [transition.returns for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )

            timing_start = self._start_gpu_training_timing()
            value_loss = compute_value_loss(self.value_net, states, returns)
            self.value_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.grad_clip)
            self.value_optimizer.step()
            timing = self._finish_gpu_training_timing(timing_start)
            if timing is not None:
                gpu_timings.append(timing)
            additional_value_updates += 1

        updates = 0
        for update_idx, batch in enumerate(self._iter_actor_batches()):
            states = torch.stack([transition.state for transition in batch], dim=0).to(
                self.device
            )
            actor_observation = self._actor_observation_from_transitions(batch)
            actions = torch.stack(
                [transition.action for transition in batch], dim=0
            ).to(self.device)
            old_logprobs = torch.tensor(
                [float(transition.old_logprob.item()) for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )
            advantages = torch.tensor(
                [transition.advantage for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )
            raw_advantages = torch.tensor(
                [transition.advantage_raw for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )
            returns = torch.tensor(
                [transition.returns for transition in batch],
                dtype=torch.float32,
                device=self.device,
            )

            batch_count = int(returns.numel())
            batch_sum = float(returns.detach().sum().item())
            total_count = self._ref_value_count + batch_count
            if total_count > 0:
                self._ref_value_running_mean = (
                    self._ref_value_running_mean * float(self._ref_value_count)
                    + batch_sum
                ) / float(total_count)
                self._ref_value_count = total_count

            value_pred = predict_values(self.value_net, states)
            value_mse = torch.nn.functional.mse_loss(
                value_pred.float(), returns.float()
            )
            value_target_oob_frac = (
                torch.logical_or(
                    returns < self.dsrl_value_v_min,
                    returns > self.dsrl_value_v_max,
                )
                .float()
                .mean()
            )
            ref_value_pred = torch.full_like(
                returns,
                fill_value=float(self._ref_value_running_mean),
            )
            ref_value_loss = torch.nn.functional.mse_loss(ref_value_pred, returns)

            timing_start = self._start_gpu_training_timing()
            new_logprobs, entropy, actor_mean, actor_logstd = (
                self._evaluate_actions_ddp(
                    actor_observation,
                    actions,
                    average_entropy=True,
                )
            )
            reference_kl, reference_kl_mean_term, reference_kl_std_term = (
                compute_initial_gaussian_reference_kl(
                    actor_mean,
                    actor_logstd,
                    reference_logstd=self.reference_actor_logstd,
                )
            )
            reference_kl_loss = self.reference_kl_coef * reference_kl
            log_ratio = (new_logprobs.float() - old_logprobs.float()).clamp(
                min=-self.max_log_ratio,
                max=self.max_log_ratio,
            )
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(
                ratio,
                1.0 - self.ppo_clip,
                1.0 + self.ppo_clip,
            )
            policy_loss = -torch.min(
                ratio * advantages,
                clipped_ratio * advantages,
            ).mean()
            entropy_loss = -self.entropy_coef * entropy.mean()

            value_loss = compute_value_loss(self.value_net, states, returns)
            total_actor_loss = policy_loss + entropy_loss + reference_kl_loss

            self.actor_optimizer.zero_grad(set_to_none=True)
            total_actor_loss.backward()
            actor_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                self.grad_clip,
            )
            self.actor_optimizer.step()

            self.value_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            value_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                self.value_net.parameters(),
                self.grad_clip,
            )
            self.value_optimizer.step()
            timing = self._finish_gpu_training_timing(timing_start)
            if timing is not None:
                gpu_timings.append(timing)

            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = (
                torch.logical_or(
                    ratio > (1.0 + self.ppo_clip),
                    ratio < (1.0 - self.ppo_clip),
                )
                .float()
                .mean()
            )
            actor_grad_norm = float(actor_grad_norm_tensor.item())
            value_grad_norm = float(value_grad_norm_tensor.item())
            if update_idx == 0:
                ratio_update0 = float(ratio.detach().mean().item())
                first_update_metrics["ratio_update0"] = ratio_update0
                first_update_metrics["ratio_update0_abs_delta_from_1"] = abs(
                    ratio_update0 - 1.0
                )
                first_update_metrics["clip_fraction_update0"] = float(
                    clip_fraction.detach().item()
                )

            metrics_acc["ppo_loss"] += float(policy_loss.detach().item())
            metrics_acc["actor_loss"] += float(total_actor_loss.detach().item())
            metrics_acc["entropy_loss"] += float(entropy_loss.detach().item())
            metrics_acc["reference_kl"] += float(reference_kl.detach().item())
            metrics_acc["reference_kl_mean_term"] += float(
                reference_kl_mean_term.detach().item()
            )
            metrics_acc["reference_kl_std_term"] += float(
                reference_kl_std_term.detach().item()
            )
            metrics_acc["reference_kl_loss"] += float(reference_kl_loss.detach().item())
            metrics_acc["approx_kl"] += float(approx_kl.detach().item())
            metrics_acc["value_loss"] += float(value_loss.detach().item())
            metrics_acc["value_mse"] += float(value_mse.detach().item())
            metrics_acc["ref_value_loss"] += float(ref_value_loss.detach().item())
            metrics_acc["entropy"] += float(entropy.detach().mean().item())
            metrics_acc["ratio"] += float(ratio.detach().mean().item())
            metrics_acc["ratio_std"] += float(ratio.detach().std(unbiased=False).item())
            metrics_acc["log_ratio_mean"] += float(log_ratio.detach().mean().item())
            metrics_acc["old_logprob_mean"] += float(
                old_logprobs.detach().mean().item()
            )
            metrics_acc["new_logprob_mean"] += float(
                new_logprobs.detach().mean().item()
            )
            metrics_acc["clip_fraction"] += float(clip_fraction.detach().item())
            metrics_acc["advantage_raw_mean"] += float(
                raw_advantages.detach().mean().item()
            )
            metrics_acc["advantage_raw_std"] += float(
                raw_advantages.detach().std(unbiased=False).item()
            )
            metrics_acc["advantage_raw_abs_mean"] += float(
                raw_advantages.detach().abs().mean().item()
            )
            metrics_acc["advantage_raw_min"] += float(
                raw_advantages.detach().min().item()
            )
            metrics_acc["advantage_raw_max"] += float(
                raw_advantages.detach().max().item()
            )
            metrics_acc["advantage_pos_frac"] += float(
                (raw_advantages.detach() > 0.0).float().mean().item()
            )
            metrics_acc["advantage_mean"] += float(advantages.detach().mean().item())
            metrics_acc["advantage_std"] += float(
                advantages.detach().std(unbiased=False).item()
            )
            metrics_acc["advantage_abs_mean"] += float(
                advantages.detach().abs().mean().item()
            )
            metrics_acc["actor_grad_norm"] += actor_grad_norm
            metrics_acc["value_grad_norm"] += value_grad_norm
            metrics_acc["value_pred_mean"] += float(value_pred.detach().mean().item())
            metrics_acc["value_pred_min"] += float(value_pred.detach().min().item())
            metrics_acc["value_pred_max"] += float(value_pred.detach().max().item())
            metrics_acc["value_target_mean"] += float(returns.detach().mean().item())
            metrics_acc["value_target_min"] += float(returns.detach().min().item())
            metrics_acc["value_target_max"] += float(returns.detach().max().item())
            metrics_acc["value_target_oob_frac"] += float(
                value_target_oob_frac.detach().item()
            )
            if self.dsrl_value_head_type == "distributional":
                metrics_acc["value_ce_loss"] += float(value_loss.detach().item())
            updates += 1

        assert updates > 0, "PPO epoch produced zero update steps"
        for key in metrics_acc:
            metrics_acc[key] /= float(updates)
        metrics_acc.update(
            {
                "actor_updates": float(updates),
                "additional_value_updates": float(additional_value_updates),
                "value_updates": float(updates + additional_value_updates),
                "ppo_update_epochs": float(self.ppo_update_epochs),
                "ppo_joint_logprob": 1.0,
            }
        )
        metrics_acc.update(first_update_metrics)
        metrics_acc.update(self._gpu_training_time_metrics(gpu_timings))
        return self._reduce_update_metrics(metrics_acc)
