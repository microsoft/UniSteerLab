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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel

from src.envs.libero.libero_env_ray import LiberoEnvRayParallel
from src.models.embodiment.modules.gaussian_policy_unsquashed import (
    GaussianPolicy as UnsquashedGaussianPolicy,
)
from src.runners.dsrl_awr_loss import (
    AWR_LOSS_MODES,
    SPLIT_REPLAY_REQUIRED_MODES,
    compute_awr_actor_loss,
)
from src.runners.dsrl_base import (
    GPU_TRAINING_TIME_SEMANTICS,
    ActorObservation,
    GpuTrainingTiming,
    LiberoDSRLBaseRunner,
    _round_nonnegative_count,
)
from src.runners.dsrl_replay import (
    ReplayBuffer,
    SuccessFailureReplayBuffer,
    UniformCompletedReplayBuffer,
    resolve_replay_capacity,
)
from src.runners.dsrl_value import (
    DSRLDistributionalValueNet,
    DSRLScalarValueNet,
    compute_value_loss,
    predict_values,
)
from src.utils.checkpoint_restore import checkpoint_restore_stage
from src.utils.dsrl_checkpoint import (
    capture_rng_state,
    restore_rng_state,
    validate_rank_payload_metadata,
)


@dataclass(frozen=True)
class AWRReplayBatch:
    actor_observation: ActorObservation | None
    states: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    returns: torch.Tensor
    success_mask: torch.Tensor


class LiberoDSRLAWRTrainer(LiberoDSRLBaseRunner):
    def _build_awr_actor(self, *, actor_log_std_init: float) -> torch.nn.Module:
        if getattr(self, "uses_actor_pixels", False):
            return self._build_real_robot_aligned_actor()
        return UnsquashedGaussianPolicy(
            input_dim=self.state_dim,
            output_dim=self.dsrl_actor_output_dim,
            hidden_dims=self.dsrl_actor_hidden_dims,
            log_std_init=actor_log_std_init,
            action_horizon=1,
            freeze_log_std=self.freeze_actor_logstd,
        )

    def _awr_actor_learning_rate(self, cfg: DictConfig) -> float:
        return float(cfg.actor.optim.dsrl_actor_lr)

    def _awr_global_minibatch_size(self, cfg: DictConfig) -> int:
        return int(cfg.algorithm.dsrl_minibatch_size)

    def _awr_actor_optimizer_parameters(self) -> list[torch.nn.Parameter]:
        return [parameter for parameter in self.actor.parameters() if parameter.requires_grad]

    def _awr_actor_checkpoint_state_dict(self) -> dict[str, Any]:
        return self._module(self.actor).state_dict()

    def _load_awr_actor_checkpoint_state_dict(
        self,
        state_dict: dict[str, Any],
    ) -> None:
        self._module(self.actor).load_state_dict(state_dict)

    def _initialize_awr_replay_checkpointing(self, cfg: DictConfig) -> None:
        del cfg

    def _awr_replay_checkpoint_state_dict(self) -> dict[str, Any]:
        return self.replay_buffer.state_dict()

    def _load_awr_replay_checkpoint_state_dict(self, state_dict: Any) -> None:
        self.replay_buffer.load_state_dict(state_dict)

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
        self._initialize_awr_training_state(cfg)
        self.rollout_progress_log_prefix = "[ray][dsrl_awr]"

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
        self.awr_beta = float(cfg.algorithm.dsrl_awr_beta)
        self.awr_weight_clip_min = float(
            cfg.algorithm.get("dsrl_awr_weight_clip_min", -20.0)
        )
        self.awr_weight_clip_max = float(
            cfg.algorithm.get("dsrl_awr_weight_clip_max", 20.0)
        )
        self.awr_max_weight = float(cfg.algorithm.get("dsrl_awr_max_weight", 0.0))
        if self.awr_beta <= 0.0:
            raise ValueError(
                f"algorithm.dsrl_awr_beta must be > 0, got {self.awr_beta}"
            )
        if self.awr_weight_clip_min > self.awr_weight_clip_max:
            raise ValueError(
                "algorithm.dsrl_awr_weight_clip_min must be <= "
                f"algorithm.dsrl_awr_weight_clip_max, got "
                f"{self.awr_weight_clip_min} > {self.awr_weight_clip_max}"
            )
        if self.awr_max_weight < 0.0:
            raise ValueError(
                f"algorithm.dsrl_awr_max_weight must be >= 0, got {self.awr_max_weight}"
            )
        self.awr_loss_mode = str(cfg.algorithm.get("awr_loss_mode", "standard")).lower()
        if self.awr_loss_mode not in AWR_LOSS_MODES:
            raise ValueError(
                "algorithm.awr_loss_mode must be one of "
                f"{sorted(AWR_LOSS_MODES)}, got {self.awr_loss_mode!r}"
            )
        self.awr_split_replay_enabled = (
            cfg.algorithm.get("split_replay", None) is not None
        )
        self.success_replay_capacity = 0
        self.failure_replay_capacity = 0
        self.success_sample_ratio = 0.0
        if self.awr_split_replay_enabled:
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
                self.awr_split_replay_enabled = False
            else:
                self.replay_buffer._balanced_batch_sizes(self.local_minibatch_size)

        self.awr_uses_success_labels = (
            self.awr_loss_mode in SPLIT_REPLAY_REQUIRED_MODES
        )
        if (
            self.awr_uses_success_labels and not self.awr_split_replay_enabled
            and not isinstance(self.replay_buffer, UniformCompletedReplayBuffer)
        ):
            raise ValueError(
                f"algorithm.awr_loss_mode={self.awr_loss_mode!r} requires "
                "algorithm.split_replay"
            )

        if self.rank == 0:
            print(
                "[ray][dsrl_awr] rollout backend switched to ray "
                f"(train_local_envs={self.train_envs_per_device})",
                flush=True,
            )
            init_summary: dict[str, Any] = {
                "dsrl_model_variant": self.dsrl_model_variant,
                "state_dim": self.state_dim,
                "awr_beta": self.awr_beta,
                "awr_weight_clip_min": self.awr_weight_clip_min,
                "awr_weight_clip_max": self.awr_weight_clip_max,
                "awr_max_weight": self.awr_max_weight,
                "awr_loss_mode": self.awr_loss_mode,
                "actor_updates_per_iter": self.actor_updates_per_iter,
                "additional_value_updates_per_iter": self.additional_value_updates_per_iter,
                "local_minibatch_size": self.local_minibatch_size,
                "global_minibatch_size": self.global_minibatch_size,
                "split_replay_enabled": self.awr_split_replay_enabled,
            }
            if self.awr_split_replay_enabled:
                init_summary.update(
                    {
                        "success_replay_capacity_in_iters": self.success_replay_capacity_in_iters,
                        "failure_replay_capacity_in_iters": self.failure_replay_capacity_in_iters,
                        "success_replay_capacity": self.success_replay_capacity,
                        "failure_replay_capacity": self.failure_replay_capacity,
                        "success_sample_ratio": self.success_sample_ratio,
                    }
                )
            print(
                f"[ray][dsrl_awr][init] {json.dumps(init_summary, sort_keys=True)}",
                flush=True,
            )

        self._initialize_awr_replay_checkpointing(cfg)
        self._configure_checkpoint_identity("dsrl_awr")
        self.resume_dir = self._resolve_awr_resume_dir(
            cfg.runner.get("resume_dir", None)
        )
        self.start_iter_idx = 0
        if self.resume_dir is not None:
            self.start_iter_idx = self._load_awr_checkpoint(self.resume_dir)
        self._validate_resume_boundary(self.start_iter_idx)

        if self.rank == 0 and self.resume_dir is not None:
            print(
                "[ray][dsrl_awr][resume] start_iter_idx="
                f"{self.start_iter_idx} resume_dir={self.resume_dir}",
                flush=True,
            )

    def _initialize_awr_training_state(self, cfg: DictConfig) -> None:
        self.actor_update_ratio = float(cfg.algorithm.actor_update_ratio)
        self.additional_value_update_ratio = float(
            cfg.algorithm.additional_value_update_ratio
        )
        if self.actor_update_ratio <= 0.0:
            raise ValueError(
                f"algorithm.actor_update_ratio must be > 0, got {self.actor_update_ratio}"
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
        self.actor = self._build_awr_actor(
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

        self.actor_lr = self._awr_actor_learning_rate(cfg)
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
            self._awr_actor_optimizer_parameters(),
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
        self.global_minibatch_size = self._awr_global_minibatch_size(cfg)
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
                "algorithm.dsrl_minibatch_size is interpreted as a global AWR "
                f"minibatch and must be divisible by world_size={self.world_size}, "
                f"got {self.global_minibatch_size}"
            )
        self.local_minibatch_size = (
            self.global_minibatch_size
            if self.centralized_actor_learner
            else self.global_minibatch_size // self.world_size
        )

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
        self.replay_buffer = ReplayBuffer(
            capacity=self.replay_capacity,
            num_envs=self.train_envs_per_device,
            verbose=self.rank == 0,
        )

    @staticmethod
    def _normalize_and_clip_advantages(
        advantages: torch.Tensor,
        *,
        do_adv_norm: bool,
        adv_norm_eps: float,
        advantage_clip: float,
    ) -> torch.Tensor:
        normalized = advantages.float()
        if not do_adv_norm:
            return normalized
        mean = normalized.mean()
        std = normalized.std(unbiased=False)
        normalized = (normalized - mean) / (std + float(adv_norm_eps))
        return torch.clamp(
            normalized,
            min=-float(advantage_clip),
            max=float(advantage_clip),
        )

    @staticmethod
    def _compute_awr_weights(
        advantages: torch.Tensor,
        *,
        beta: float,
        weight_clip_min: float,
        weight_clip_max: float,
        max_weight: float,
    ) -> torch.Tensor:
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        if weight_clip_min > weight_clip_max:
            raise ValueError(
                "weight_clip_min must be <= weight_clip_max, "
                f"got {weight_clip_min} > {weight_clip_max}"
            )
        if max_weight < 0.0:
            raise ValueError(f"max_weight must be >= 0, got {max_weight}")
        scaled_advantages = torch.clamp(
            advantages.float() / float(beta),
            min=float(weight_clip_min),
            max=float(weight_clip_max),
        )
        weights = torch.exp(scaled_advantages)
        if max_weight > 0.0:
            weights = torch.clamp(weights, max=float(max_weight))
        return weights

    def _resolve_awr_resume_dir(self, raw_resume_dir: Any) -> Path | None:
        return self._resolve_dsrl_resume_dir(
            raw_resume_dir,
            algorithm_label="DSRL-AWR",
        )

    def _load_awr_checkpoint(self, checkpoint_dir: Path) -> int:
        with checkpoint_restore_stage(self.rank, "metadata"):
            committed_metadata = self._validate_checkpoint_for_resume(checkpoint_dir)
        checkpoint_path = self._checkpoint_rank_path(checkpoint_dir, self.rank)
        with checkpoint_restore_stage(self.rank, "rank_payload"):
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

        value_module = (
            self.value_net.module
            if hasattr(self.value_net, "module")
            else self.value_net
        )
        with checkpoint_restore_stage(self.rank, "model_and_optimizers"):
            self._load_awr_actor_checkpoint_state_dict(actor_state_dict)
            value_module.load_state_dict(value_state_dict)
            self.actor_optimizer.load_state_dict(actor_optimizer_state_dict)
            self.value_optimizer.load_state_dict(value_optimizer_state_dict)

        replay_state_dict = payload.get("replay_state_dict")
        if replay_state_dict is None:
            raise KeyError(f"replay_state_dict missing in {checkpoint_path}")
        with checkpoint_restore_stage(self.rank, "replay"):
            self._load_awr_replay_checkpoint_state_dict(replay_state_dict)
        if "ref_value_running_mean" not in payload or "ref_value_count" not in payload:
            raise KeyError(f"reference value statistics missing in {checkpoint_path}")
        self._ref_value_running_mean = float(payload["ref_value_running_mean"])
        self._ref_value_count = int(payload["ref_value_count"])
        with checkpoint_restore_stage(self.rank, "environment_timing_rng"):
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
                "[ray][dsrl_awr][resume] loaded checkpoint "
                f"dir={checkpoint_dir} next_iter_idx={next_iter_idx} "
                f"rng_restored={rng_restored} replay_restored=True "
                f"gpu_training_time_restored={gpu_training_time_restored} "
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
        entropy = torch.zeros_like(logprob)
        if not deterministic:
            action_dim = float(max(int(noise.shape[-1]), 1))
            entropy = distribution.entropy() / action_dim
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
        log_prob = distribution.log_prob(actions) / action_dim
        entropy = distribution.entropy()
        if average_entropy:
            entropy = entropy / action_dim
        return (
            log_prob.float(),
            entropy.float(),
            distribution.mean.float(),
            torch.log(distribution.stddev).float(),
        )

    def _resolve_split_replay_capacity(self, capacity_in_iters: float) -> int:
        return resolve_replay_capacity(
            local_transitions_per_iter=self.train_local_transitions_per_iter,
            num_envs=self.train_envs_per_device,
            capacity_in_iters=capacity_in_iters,
        )

    def _local_replay_ready(self) -> bool:
        if self.awr_split_replay_enabled:
            return self.replay_buffer.ready(self.local_minibatch_size)
        return len(self.replay_buffer.effective_entries()) > 0

    def _sample_replay_batch(
        self,
        *,
        include_actor_observation: bool = True,
    ) -> AWRReplayBatch:
        if self.awr_split_replay_enabled or isinstance(
            self.replay_buffer, UniformCompletedReplayBuffer
        ):
            labeled_batch = self.replay_buffer.sample_with_outcomes(
                self.local_minibatch_size
            )
            batch = [transition for transition, _ in labeled_batch]
            success_labels = [success for _, success in labeled_batch]
            success_mask = torch.tensor(
                success_labels,
                dtype=torch.bool,
                device=self.device,
            )
        else:
            batch = self.replay_buffer.sample(self.local_minibatch_size)
            success_mask = torch.zeros(
                len(batch),
                dtype=torch.bool,
                device=self.device,
            )
        states = torch.stack([transition.state for transition in batch], dim=0).to(
            self.device
        )
        actor_observation = (
            self._actor_observation_from_transitions(batch)
            if include_actor_observation
            else None
        )
        actions = torch.stack([transition.action for transition in batch], dim=0).to(
            self.device
        )
        old_logprobs = torch.tensor(
            [float(transition.old_logprob.item()) for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        returns = torch.tensor(
            [transition.returns for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        return AWRReplayBatch(
            actor_observation=actor_observation,
            states=states,
            actions=actions,
            old_logprobs=old_logprobs,
            returns=returns,
            success_mask=success_mask,
        )

    def _update_ref_value_running_mean(self, returns: torch.Tensor) -> None:
        batch_count = int(returns.numel())
        batch_sum = float(returns.detach().sum().item())
        total_count = self._ref_value_count + batch_count
        if total_count <= 0:
            return
        self._ref_value_running_mean = (
            self._ref_value_running_mean * float(self._ref_value_count) + batch_sum
        ) / float(total_count)
        self._ref_value_count = total_count

    def _run_awr_epoch(self) -> dict[str, float]:
        if self.centralized_actor_learner:
            if not self._local_replay_ready():
                return {}
        else:
            global_ready = torch.tensor(
                1 if self._local_replay_ready() else 0,
                dtype=torch.int64,
                device=self.device,
            )
            dist.all_reduce(global_ready, op=dist.ReduceOp.MIN)
            if int(global_ready.item()) == 0:
                return {}

        gpu_timings: list[GpuTrainingTiming] = []
        for _ in range(self.additional_value_updates_per_iter):
            replay_batch = self._sample_replay_batch(
                include_actor_observation=False
            )
            timing_start = self._start_gpu_training_timing()
            value_loss = compute_value_loss(
                self.value_net,
                replay_batch.states,
                replay_batch.returns,
            )
            self.value_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.grad_clip)
            self.value_optimizer.step()
            timing = self._finish_gpu_training_timing(timing_start)
            if timing is not None:
                gpu_timings.append(timing)

        metrics_acc = {
            "actor_loss": 0.0,
            "actor_positive_loss": 0.0,
            "actor_active_fraction": 0.0,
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
            "success_logprob_mean": 0.0,
            "failure_logprob_mean": 0.0,
            "success_sample_fraction": 0.0,
            "replay_actor_mean_abs_mean": 0.0,
            "replay_actor_std_mean": 0.0,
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
            "awr_weight_mean": 0.0,
            "awr_weight_std": 0.0,
            "awr_weight_min": 0.0,
            "awr_weight_max": 0.0,
            "actor_updates": float(self.actor_updates_per_iter),
            "additional_value_updates": float(self.additional_value_updates_per_iter),
            "value_updates": float(
                self.actor_updates_per_iter + self.additional_value_updates_per_iter
            ),
            "awr_skipped": 0.0,
            "actor_updates_skipped_no_success": 0.0,
        }
        if self.dsrl_value_head_type == "distributional":
            metrics_acc["value_ce_loss"] = 0.0

        first_update_metrics: dict[str, float] = {}
        updates = 0
        for update_idx in range(self.actor_updates_per_iter):
            replay_batch = self._sample_replay_batch()
            actor_observation = replay_batch.actor_observation
            states = replay_batch.states
            actions = replay_batch.actions
            old_logprobs = replay_batch.old_logprobs
            returns = replay_batch.returns
            success_mask = replay_batch.success_mask
            if actor_observation is None:
                raise RuntimeError("AWR actor update requires actor observation")
            self._update_ref_value_running_mean(returns)

            timing_start = self._start_gpu_training_timing()
            new_logprobs, entropy, actor_mean, actor_logstd = (
                self._evaluate_actions_ddp(
                    actor_observation,
                    actions,
                    average_entropy=True,
                )
            )
            value_pred = predict_values(self.value_net, states)
            raw_advantages = returns - value_pred.detach().float()
            actor_has_samples = not (
                self.awr_loss_mode == "success_label_active_mean"
                and not bool(success_mask.any())
            )
            weights = self._compute_awr_weights(
                raw_advantages,
                beta=self.awr_beta,
                weight_clip_min=self.awr_weight_clip_min,
                weight_clip_max=self.awr_weight_clip_max,
                max_weight=self.awr_max_weight,
            )
            if actor_has_samples:
                actor_loss, actor_positive_loss, actor_active_fraction = compute_awr_actor_loss(
                    logprob=new_logprobs,
                    weights=weights,
                    entropy=entropy,
                    entropy_coef=self.entropy_coef,
                    raw_advantages=raw_advantages,
                    success_mask=success_mask,
                    loss_mode=self.awr_loss_mode,
                )
            else:
                # No resampling: this draw updates value only. In particular,
                # do not step AdamW with zero gradients (momentum/weight decay).
                actor_loss = torch.zeros((), device=self.device)
                actor_positive_loss = actor_loss
                actor_active_fraction = actor_loss

            value_loss = compute_value_loss(self.value_net, states, returns)
            self.actor_optimizer.zero_grad(set_to_none=True)
            if actor_has_samples:
                actor_loss.backward()
                actor_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.grad_clip
                )
                self.actor_optimizer.step()
            else:
                actor_grad_norm_tensor = torch.zeros((), device=self.device)
                metrics_acc["actor_updates"] -= 1.0
                metrics_acc["actor_updates_skipped_no_success"] += 1.0

            self.value_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            value_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                self.value_net.parameters(), self.grad_clip
            )
            self.value_optimizer.step()
            timing = self._finish_gpu_training_timing(timing_start)
            if timing is not None:
                gpu_timings.append(timing)

            log_ratio = (new_logprobs.detach().float() - old_logprobs.float()).clamp(
                min=-self.max_log_ratio,
                max=self.max_log_ratio,
            )
            ratio = torch.exp(log_ratio)
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            advantages = self._normalize_and_clip_advantages(
                raw_advantages,
                do_adv_norm=self.do_adv_norm,
                adv_norm_eps=self.adv_norm_eps,
                advantage_clip=self.advantage_clip,
            )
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
                returns, fill_value=float(self._ref_value_running_mean)
            )
            ref_value_loss = torch.nn.functional.mse_loss(ref_value_pred, returns)
            actor_grad_norm = float(actor_grad_norm_tensor.item())
            value_grad_norm = float(value_grad_norm_tensor.item())

            if update_idx == 0:
                ratio_update0 = float(ratio.detach().mean().item())
                first_update_metrics["ratio_update0"] = ratio_update0
                first_update_metrics["ratio_update0_abs_delta_from_1"] = abs(
                    ratio_update0 - 1.0
                )

            metrics_acc["actor_loss"] += float(actor_loss.detach().item())
            metrics_acc["actor_positive_loss"] += float(
                actor_positive_loss.detach().item()
            )
            metrics_acc["actor_active_fraction"] += float(
                actor_active_fraction.detach().item()
            )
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
            failure_mask = torch.logical_not(success_mask)
            if bool(success_mask.any()):
                metrics_acc["success_logprob_mean"] += float(
                    new_logprobs.detach()[success_mask].mean().item()
                )
            if bool(failure_mask.any()):
                metrics_acc["failure_logprob_mean"] += float(
                    new_logprobs.detach()[failure_mask].mean().item()
                )
            metrics_acc["success_sample_fraction"] += float(
                success_mask.float().mean().item()
            )
            metrics_acc["replay_actor_mean_abs_mean"] += float(
                actor_mean.detach().abs().mean().item()
            )
            metrics_acc["replay_actor_std_mean"] += float(
                actor_logstd.detach().exp().mean().item()
            )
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
            metrics_acc["awr_weight_mean"] += float(weights.detach().mean().item())
            metrics_acc["awr_weight_std"] += float(
                weights.detach().std(unbiased=False).item()
            )
            metrics_acc["awr_weight_min"] += float(weights.detach().min().item())
            metrics_acc["awr_weight_max"] += float(weights.detach().max().item())
            if self.dsrl_value_head_type == "distributional":
                metrics_acc["value_ce_loss"] += float(value_loss.detach().item())
            updates += 1

        assert updates > 0, "AWR epoch produced zero update steps"
        for key in metrics_acc:
            if key in {
                "actor_updates",
                "additional_value_updates",
                "value_updates",
                "awr_skipped",
                "actor_updates_skipped_no_success",
            }:
                continue
            metrics_acc[key] /= float(updates)
        metrics_acc.update(first_update_metrics)
        metrics_acc.update(self._gpu_training_time_metrics(gpu_timings))
        return self._reduce_update_metrics(metrics_acc)

    def _save_checkpoint(self, *, iter_idx: int, save_reason: str) -> None:
        global_step = int(iter_idx) + 1
        checkpoint_dir = self._checkpoint_dir(global_step)
        if self._existing_checkpoint_is_committed(
            checkpoint_dir,
            log_prefix="[ray][dsrl_awr][checkpoint]",
        ):
            return
        discarded_pending_transitions = self._prepare_checkpoint_boundary()
        rng_state = capture_rng_state(self.device)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        value_module = (
            self.value_net.module
            if hasattr(self.value_net, "module")
            else self.value_net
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
                "value_head_type": str(self.dsrl_value_head_type),
                "replay_size": int(len(self.replay_buffer)),
                "discarded_pending_transitions": int(discarded_pending_transitions),
                "environment_boundary": "reset",
                "awr_beta": float(self.awr_beta),
                "awr_weight_clip_min": float(self.awr_weight_clip_min),
                "awr_weight_clip_max": float(self.awr_weight_clip_max),
                "awr_max_weight": float(self.awr_max_weight),
                "awr_loss_mode": str(self.awr_loss_mode),
                "split_replay_enabled": bool(self.awr_split_replay_enabled),
                "success_replay_capacity": int(self.success_replay_capacity),
                "failure_replay_capacity": int(self.failure_replay_capacity),
                "success_sample_ratio": float(self.success_sample_ratio),
            },
            "actor_state_dict": self._awr_actor_checkpoint_state_dict(),
            "value_state_dict": value_module.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "value_optimizer_state_dict": self.value_optimizer.state_dict(),
            "replay_state_dict": self._awr_replay_checkpoint_state_dict(),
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
            log_prefix="[ray][dsrl_awr][checkpoint]",
        )
        if self.rank == 0 and committed:
            print(
                (
                    "[ray][dsrl_awr][checkpoint] saved checkpoint "
                    f"dir={checkpoint_dir} global_step={global_step} "
                    f"iter={iter_idx} save_reason={save_reason}"
                ),
                flush=True,
            )
