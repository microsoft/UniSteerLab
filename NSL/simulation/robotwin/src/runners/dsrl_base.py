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

import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.envs import build_dsrl_env_backend, build_dsrl_generator
from src.envs.dsrl_env_wrapper import DSRLEnvWrapper, wrap_dsrl_env
from src.runners.dsrl_replay import Transition
from src.utils.dsrl_checkpoint import (
    DSRL_LEARNER_SEMANTICS_VERSION,
    DSRL_UPDATE_BUDGET_SEMANTICS,
    atomic_torch_save,
    build_dsrl_config_identity,
    checkpoint_step,
    commit_checkpoint_metadata,
    config_identity_signature,
    latest_complete_checkpoint_dir,
    prepare_checkpoint_write,
    resolve_checkpoint_dir,
    resolve_process_attempt_id,
    validate_checkpoint_dir,
    write_rank_commit_marker,
)
from src.utils.metric_logger import MetricLogger
from src.utils.reset_id_logging import (
    ParallelEnvResetIdLogger,
    ParallelEnvTrajectoryOutcomeLogger,
)

GpuTrainingTiming = tuple[torch.cuda.Event, torch.cuda.Event]
GPU_TRAINING_TIME_SEMANTICS = "core_cuda_only"
ActorObservation = torch.Tensor | dict[str, torch.Tensor]


def _reduce_mean_dict(
    metrics: dict[str, float], device: torch.device
) -> dict[str, float]:
    if not metrics:
        return {}
    keys = sorted(metrics.keys())
    values = torch.tensor(
        [metrics[key] for key in keys], dtype=torch.float64, device=device
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= float(dist.get_world_size())
    return {key: float(values[idx].item()) for idx, key in enumerate(keys)}


def _to_bool(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.detach().cpu().item())
    return bool(value)


def _round_nonnegative_count(value: float, *, name: str, min_count: int) -> int:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    rounded = int(math.floor(value + 0.5))
    return max(min_count, rounded)


class DSRLBaseRunner:
    requires_next_actor_pixels = False
    centralized_actor_learner = False

    @staticmethod
    def _validate_eval_group_name(group_name: str) -> None:
        if (
            not group_name.startswith("eval")
            or not group_name.replace("_", "").isalnum()
        ):
            raise ValueError(
                "Eval metric prefixes must start with 'eval' and contain only "
                f"letters, digits, or underscores, got {group_name!r}"
            )

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

        model_type = str(cfg.actor.model.model_type).lower()
        env_type = str(cfg.env.train.env_type).lower()
        if env_type not in {"libero", "robotwin"}:
            raise ValueError(f"Unsupported DSRL environment: {env_type}")
        eval_env_type = str(cfg.env.eval.env_type).lower()
        if eval_env_type != env_type:
            raise ValueError(
                f"Train/eval environment types must match: {env_type} != {eval_env_type}"
            )
        if model_type not in {"smolvla", "pi0"}:
            raise ValueError(f"Unsupported DSRL model: {model_type}")
        self.rank = int(os.environ["RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.base_seed = int(cfg.actor.seed)
        self.process_seed = self.base_seed + self.rank
        random.seed(self.process_seed)
        np.random.seed(self.process_seed)
        torch.manual_seed(self.process_seed)

        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            backend = "nccl"
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            backend = "gloo"
            self.device = torch.device("cpu")

        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        self.attempt_id = resolve_process_attempt_id(self.rank)

        self.val_check_interval = int(cfg.runner.val_check_interval)
        self.only_eval = bool(cfg.runner.only_eval)
        self.train_envs_per_device = int(cfg.runner.train_envs_per_device)
        self.eval_envs_per_device = int(cfg.runner.eval_envs_per_device)
        if self.train_envs_per_device <= 0:
            raise ValueError(
                f"runner.train_envs_per_device must be > 0, got {self.train_envs_per_device}"
            )
        if self.eval_envs_per_device <= 0:
            raise ValueError(
                f"runner.eval_envs_per_device must be > 0, got {self.eval_envs_per_device}"
            )
        self.train_global_num_envs = self.train_envs_per_device * self.world_size
        self.eval_global_num_envs = self.eval_envs_per_device * self.world_size

        self.train_max_steps_per_traj = int(cfg.env.train.max_steps_per_traj)
        self.eval_max_steps_per_traj = int(cfg.env.eval.max_steps_per_traj)
        if self.train_max_steps_per_traj <= 0:
            raise ValueError(
                "env.train.max_steps_per_traj must be > 0, "
                f"got {self.train_max_steps_per_traj}"
            )
        if self.eval_max_steps_per_traj <= 0:
            raise ValueError(
                "env.eval.max_steps_per_traj must be > 0, "
                f"got {self.eval_max_steps_per_traj}"
            )

        self.env: DSRLEnvWrapper | None = None
        self.eval_env: DSRLEnvWrapper | None = None
        self.eval_metric_prefix = "eval"
        self.extra_eval_envs: dict[str, DSRLEnvWrapper] = {}
        self.extra_eval_group_cfgs: dict[str, DictConfig] = {}
        try:
            env_cfg = OmegaConf.create(
                OmegaConf.to_container(cfg.env.train, resolve=True)
            )
            env_cfg.total_num_envs = self.train_envs_per_device
            train_backend = self._build_environment_backend(
                env_cfg,
                num_envs=self.train_envs_per_device,
                mode="train",
            )
            self.env = wrap_dsrl_env(train_backend)

            if self.val_check_interval > 0 or self.only_eval:
                eval_env_cfg = OmegaConf.create(
                    OmegaConf.to_container(cfg.env.eval, resolve=True)
                )
                eval_env_cfg.total_num_envs = self.eval_envs_per_device
                self.eval_metric_prefix = str(
                    eval_env_cfg.get("eval_group_name", "eval")
                )
                self._validate_eval_group_name(self.eval_metric_prefix)
                eval_backend = self._build_environment_backend(
                    eval_env_cfg,
                    num_envs=self.eval_envs_per_device,
                    mode=self.eval_metric_prefix,
                )
                self.eval_env = wrap_dsrl_env(eval_backend)

                extra_eval_groups = cfg.env.get("extra_eval_groups", {})
                for group_name, group_cfg in extra_eval_groups.items():
                    group_name = str(group_name)
                    self._validate_eval_group_name(group_name)
                    if group_name == self.eval_metric_prefix:
                        raise ValueError(
                            f"Duplicate eval metric prefix: {group_name!r}"
                        )
                    resolved_group_cfg = OmegaConf.create(
                        OmegaConf.to_container(group_cfg, resolve=True)
                    )
                    group_env_type = str(resolved_group_cfg.env_type).lower()
                    if group_env_type != env_type:
                        raise ValueError(
                            "Train/extra-eval environment types must match: "
                            f"{env_type} != {group_env_type} for {group_name!r}"
                        )
                    resolved_group_cfg.total_num_envs = self.eval_envs_per_device
                    group_backend = self._build_environment_backend(
                        resolved_group_cfg,
                        num_envs=self.eval_envs_per_device,
                        mode=group_name,
                    )
                    self.extra_eval_group_cfgs[group_name] = resolved_group_cfg
                    self.extra_eval_envs[group_name] = wrap_dsrl_env(group_backend)
            self.generator = build_dsrl_generator(
                env_type,
                model_type=model_type,
                model_cfg=copy.deepcopy(cfg.actor.model),
                env_backend=train_backend,
            )
        except Exception:
            self.close_environments()
            raise

        self.max_iters = int(cfg.runner.max_iters)
        self.save_interval = int(cfg.runner.get("save_interval", 20))
        self.num_execute_steps = int(cfg.runner.num_execute_steps)
        if self.num_execute_steps <= 0:
            raise ValueError(
                f"runner.num_execute_steps must be > 0, got {self.num_execute_steps}"
            )
        if self.max_iters <= 0:
            raise ValueError(f"runner.max_iters must be > 0, got {self.max_iters}")
        if self.save_interval <= 0:
            raise ValueError(
                f"runner.save_interval must be > 0, got {self.save_interval}"
            )
        self.train_env_steps_per_iter_target = int(
            cfg.algorithm.train_env_steps_per_iter
        )
        self.eval_env_steps_per_iter_target = int(cfg.algorithm.eval_env_steps_per_iter)
        if self.train_env_steps_per_iter_target <= 0:
            raise ValueError(
                "algorithm.train_env_steps_per_iter must be > 0, "
                f"got {self.train_env_steps_per_iter_target}"
            )
        if self.eval_env_steps_per_iter_target <= 0:
            raise ValueError(
                "algorithm.eval_env_steps_per_iter must be > 0, "
                f"got {self.eval_env_steps_per_iter_target}"
            )

        self.chunk_size = int(self.generator.policy.config.chunk_size)
        self.max_action_dim = int(self.generator.policy.config.max_action_dim)
        if self.num_execute_steps > self.chunk_size:
            raise ValueError(
                "runner.num_execute_steps must be <= policy chunk_size, "
                f"got num_execute_steps={self.num_execute_steps}, chunk_size={self.chunk_size}"
            )
        self.dsrl_noise_dim = self.chunk_size * self.max_action_dim
        self.dsrl_noise_layout = str(cfg.actor.model.dsrl_noise_layout).lower()
        self.dsrl_single_noise_dim = int(cfg.actor.model.dsrl_single_noise_dim)
        self.dsrl_noise_repeat_horizon = int(cfg.actor.model.dsrl_noise_repeat_horizon)
        self.dsrl_hidden_dim = int(cfg.actor.model.dsrl_hidden_dim)
        self.dsrl_actor_num_layers = int(cfg.actor.model.dsrl_actor_num_layers)
        expected_variant = f"{model_type}_pooled_proprio"
        self.dsrl_model_variant = str(
            cfg.actor.model.get("dsrl_model_variant", expected_variant)
        ).lower()
        if self.dsrl_model_variant != expected_variant:
            raise ValueError(
                "This DSRL runtime currently supports only the "
                f"{expected_variant!r} actor path, got "
                f"{self.dsrl_model_variant!r}"
            )
        self.uses_actor_pixels = False
        if self.dsrl_actor_num_layers <= 0:
            raise ValueError(
                f"actor.model.dsrl_actor_num_layers must be > 0, got {self.dsrl_actor_num_layers}"
            )
        if not hasattr(self.generator, "get_dsrl_state_dim"):
            raise AttributeError(
                "The policy must implement get_dsrl_state_dim() for DSRL"
            )
        self.state_dim = int(self.generator.get_dsrl_state_dim())

        configured_noise_dim = int(cfg.actor.model.dsrl_noise_dim)
        if configured_noise_dim != self.dsrl_noise_dim:
            raise ValueError(
                "actor.model.dsrl_noise_dim must match policy noise size "
                f"(chunk_size * max_action_dim = {self.dsrl_noise_dim}), got {configured_noise_dim}"
            )
        if self.dsrl_noise_layout == "full_chunk":
            self.dsrl_actor_output_dim = self.dsrl_noise_dim
        elif self.dsrl_noise_layout == "repeat_single":
            if self.dsrl_single_noise_dim != self.max_action_dim:
                raise ValueError(
                    "actor.model.dsrl_single_noise_dim must equal policy max_action_dim "
                    f"for repeat_single mode, got dsrl_single_noise_dim={self.dsrl_single_noise_dim}, "
                    f"max_action_dim={self.max_action_dim}"
                )
            if self.dsrl_noise_repeat_horizon != self.chunk_size:
                raise ValueError(
                    "actor.model.dsrl_noise_repeat_horizon must equal policy chunk_size "
                    f"for repeat_single mode, got dsrl_noise_repeat_horizon={self.dsrl_noise_repeat_horizon}, "
                    f"chunk_size={self.chunk_size}"
                )
            self.dsrl_actor_output_dim = self.dsrl_single_noise_dim
        else:
            raise ValueError(
                "actor.model.dsrl_noise_layout must be either 'full_chunk' or 'repeat_single', "
                f"got {self.dsrl_noise_layout}"
            )

        self.freeze_actor_logstd = bool(
            cfg.actor.model.get("freeze_actor_logstd", False)
        )

        self.chunk_gamma = float(cfg.algorithm.gamma)
        self.grad_clip = float(cfg.actor.optim.clip_grad)

        self.train_global_env_steps_per_chunk = (
            self.train_global_num_envs * self.num_execute_steps
        )
        self.eval_global_env_steps_per_chunk = (
            self.eval_global_num_envs * self.num_execute_steps
        )
        self.train_chunks_per_iter_float = float(
            self.train_env_steps_per_iter_target
        ) / float(self.train_global_env_steps_per_chunk)
        self.eval_chunks_per_iter_float = float(
            self.eval_env_steps_per_iter_target
        ) / float(self.eval_global_env_steps_per_chunk)
        self.train_chunks_per_iter = _round_nonnegative_count(
            self.train_chunks_per_iter_float,
            name="train_chunks_per_iter",
            min_count=1,
        )
        self.eval_chunks_per_iter = _round_nonnegative_count(
            self.eval_chunks_per_iter_float,
            name="eval_chunks_per_iter",
            min_count=1,
        )
        self.train_nominal_env_steps_per_iter = (
            self.train_chunks_per_iter * self.train_global_env_steps_per_chunk
        )
        self.eval_nominal_env_steps_per_iter = (
            self.eval_chunks_per_iter * self.eval_global_env_steps_per_chunk
        )
        self.train_local_transitions_per_iter = (
            self.train_envs_per_device * self.train_chunks_per_iter
        )
        self.train_global_transitions_per_iter = (
            self.train_global_num_envs * self.train_chunks_per_iter
        )
        self.eval_local_transitions_per_iter = (
            self.eval_envs_per_device * self.eval_chunks_per_iter
        )
        self.eval_global_transitions_per_iter = (
            self.eval_global_num_envs * self.eval_chunks_per_iter
        )

        self.log_path = Path(
            str(cfg.runner.logger.get("log_path", "logs"))
        ).expanduser()
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.checkpoint_root_dir = self.log_path / "checkpoints"
        self.checkpoint_root_dir.mkdir(parents=True, exist_ok=True)
        self.task_suite_name = str(cfg.env.train.task_suite_name)
        self.task_id = int(cfg.env.train.specific_task_id)
        self.checkpoint_algorithm: str | None = None
        self.checkpoint_config_identity: dict[str, Any] | None = None
        self.checkpoint_config_signature: str | None = None
        self.rollout_heartbeat_interval_chunks = int(
            cfg.runner.logger.get("rollout_heartbeat_interval_chunks", 0)
        )
        self.rollout_heartbeat_interval_seconds = float(
            cfg.runner.logger.get("rollout_heartbeat_interval_seconds", 0.0)
        )
        if self.rollout_heartbeat_interval_chunks < 0:
            raise ValueError(
                "runner.logger.rollout_heartbeat_interval_chunks must be >= 0, "
                f"got {self.rollout_heartbeat_interval_chunks}"
            )
        if self.rollout_heartbeat_interval_seconds < 0.0:
            raise ValueError(
                "runner.logger.rollout_heartbeat_interval_seconds must be >= 0, "
                f"got {self.rollout_heartbeat_interval_seconds}"
            )
        write_progress_files = os.environ.get("DSRL_WRITE_PROGRESS_FILES", "1").lower()
        if write_progress_files not in {"0", "1"}:
            raise ValueError(
                "DSRL_WRITE_PROGRESS_FILES must be 0 or 1, "
                f"got {write_progress_files!r}"
            )
        self.write_rollout_progress_files = write_progress_files == "1"
        self.rollout_progress_log_prefix = "[noray][dsrl]"
        self._last_rollout_heartbeat_monotonic: dict[str, float] = {}

        self.start_iter_idx = 0
        self.gpu_training_time_attempt_cumulative_sec = 0.0
        self.gpu_training_time_cumulative_sec = 0.0
        # Open TensorBoard after restoring the training step.
        self.metric_logger: MetricLogger | None = None
        self.rollout_reset_id_logger = ParallelEnvResetIdLogger(
            self.log_path / f"rollout_reset_ids_rank{self.rank}.jsonl",
            rank=self.rank,
            local_num_envs=self.train_envs_per_device,
            mode="rollout",
            attempt_id=self.attempt_id,
        )
        self.rollout_trajectory_outcome_logger = ParallelEnvTrajectoryOutcomeLogger(
            self.log_path / f"rollout_trajectory_outcomes_rank{self.rank}.jsonl",
            rank=self.rank,
            local_num_envs=self.train_envs_per_device,
            mode="rollout",
            attempt_id=self.attempt_id,
        )
        self.eval_reset_id_logger = None
        self.eval_trajectory_outcome_logger = None
        self.extra_eval_reset_id_loggers: dict[str, ParallelEnvResetIdLogger] = {}
        self.extra_eval_trajectory_outcome_loggers: dict[
            str, ParallelEnvTrajectoryOutcomeLogger
        ] = {}
        if self.eval_env is not None:
            self.eval_reset_id_logger = ParallelEnvResetIdLogger(
                self.log_path
                / f"{self.eval_metric_prefix}_reset_ids_rank{self.rank}.jsonl",
                rank=self.rank,
                local_num_envs=self.eval_envs_per_device,
                mode=self.eval_metric_prefix,
                attempt_id=self.attempt_id,
            )
            self.eval_trajectory_outcome_logger = ParallelEnvTrajectoryOutcomeLogger(
                self.log_path
                / f"{self.eval_metric_prefix}_trajectory_outcomes_rank{self.rank}.jsonl",
                rank=self.rank,
                local_num_envs=self.eval_envs_per_device,
                mode=self.eval_metric_prefix,
                attempt_id=self.attempt_id,
            )
        for group_name in self.extra_eval_envs:
            self.extra_eval_reset_id_loggers[group_name] = ParallelEnvResetIdLogger(
                self.log_path / f"{group_name}_reset_ids_rank{self.rank}.jsonl",
                rank=self.rank,
                local_num_envs=self.eval_envs_per_device,
                mode=group_name,
                attempt_id=self.attempt_id,
            )
            self.extra_eval_trajectory_outcome_loggers[group_name] = (
                ParallelEnvTrajectoryOutcomeLogger(
                    self.log_path
                    / f"{group_name}_trajectory_outcomes_rank{self.rank}.jsonl",
                    rank=self.rank,
                    local_num_envs=self.eval_envs_per_device,
                    mode=group_name,
                    attempt_id=self.attempt_id,
                )
            )

        self.save_eval_video = bool(cfg.runner.save_eval_video)
        self.save_rollout_video = bool(cfg.runner.save_rollout_video)
        self.chunk_observation_mode = os.environ.get(
            "CHUNK_OBSERVATION_MODE",
            "last",
        )
        if self.chunk_observation_mode not in {"all", "last"}:
            raise ValueError(
                "CHUNK_OBSERVATION_MODE must be 'all' or 'last', "
                f"got {self.chunk_observation_mode!r}"
            )
        self.eval_video_base_dir = str(cfg.runner.eval_video_base_dir)
        self.rollout_video_base_dir = str(cfg.runner.rollout_video_base_dir)
        self._video_traj_counter = self.rank * 1_000_000
        self._train_obs: dict[str, Any] | None = None
        self._train_dsrl_states: torch.Tensor | None = None
        self._train_prefix: dict[str, Any] | None = None
        self._train_instruction_logged = False
        self._train_episode_steps_by_env = torch.zeros(
            self.train_envs_per_device,
            dtype=torch.int64,
        )
        self._checkpoint_environment_state: dict[str, Any] | None = None

        if self.rank == 0:
            init_summary = {
                "max_iters": self.max_iters,
                "save_interval": self.save_interval,
                "train_envs_per_device": self.train_envs_per_device,
                "eval_envs_per_device": self.eval_envs_per_device,
                "train_global_num_envs": self.train_global_num_envs,
                "eval_global_num_envs": self.eval_global_num_envs,
                "train_max_steps_per_traj": self.train_max_steps_per_traj,
                "eval_max_steps_per_traj": self.eval_max_steps_per_traj,
                "num_execute_steps": self.num_execute_steps,
                "train_env_steps_per_iter_target": self.train_env_steps_per_iter_target,
                "eval_env_steps_per_iter_target": self.eval_env_steps_per_iter_target,
                "train_global_env_steps_per_chunk": self.train_global_env_steps_per_chunk,
                "eval_global_env_steps_per_chunk": self.eval_global_env_steps_per_chunk,
                "train_chunks_per_iter_float": self.train_chunks_per_iter_float,
                "eval_chunks_per_iter_float": self.eval_chunks_per_iter_float,
                "train_chunks_per_iter": self.train_chunks_per_iter,
                "eval_chunks_per_iter": self.eval_chunks_per_iter,
                "train_nominal_env_steps_per_iter": self.train_nominal_env_steps_per_iter,
                "eval_nominal_env_steps_per_iter": self.eval_nominal_env_steps_per_iter,
                "train_local_transitions_per_iter": self.train_local_transitions_per_iter,
                "train_global_transitions_per_iter": self.train_global_transitions_per_iter,
                "eval_local_transitions_per_iter": self.eval_local_transitions_per_iter,
                "eval_global_transitions_per_iter": self.eval_global_transitions_per_iter,
                "state_dim": self.state_dim,
                "dsrl_noise_dim": self.dsrl_noise_dim,
                "dsrl_noise_layout": self.dsrl_noise_layout,
                "dsrl_single_noise_dim": self.dsrl_single_noise_dim,
                "dsrl_noise_repeat_horizon": self.dsrl_noise_repeat_horizon,
                "dsrl_actor_output_dim": self.dsrl_actor_output_dim,
                "dsrl_hidden_dim": self.dsrl_hidden_dim,
                "dsrl_actor_num_layers": self.dsrl_actor_num_layers,
                "freeze_actor_logstd": self.freeze_actor_logstd,
                "chunk_gamma": self.chunk_gamma,
                "grad_clip": self.grad_clip,
                "world_size": self.world_size,
                "base_seed": self.base_seed,
                "process_seed": self.process_seed,
                "save_eval_video": self.save_eval_video,
                "save_rollout_video": self.save_rollout_video,
                "chunk_observation_mode": self.chunk_observation_mode,
                "eval_video_base_dir": self.eval_video_base_dir,
                "rollout_video_base_dir": self.rollout_video_base_dir,
                "log_path": str(self.log_path),
                "checkpoint_root_dir": str(self.checkpoint_root_dir),
            }
            print(
                f"[noray][dsrl][init] {json.dumps(init_summary, sort_keys=True)}",
                flush=True,
            )

    def _build_environment_backend(
        self,
        env_cfg: DictConfig,
        *,
        num_envs: int,
        mode: str,
    ):
        env_type = str(env_cfg.env_type).lower()
        backend_kind = str(env_cfg.get("backend_kind", "sync")).lower()
        if env_type == "robotwin":
            if bool(self.cfg.runner.save_eval_video) or bool(
                self.cfg.runner.save_rollout_video
            ):
                raise ValueError("RoboTwin DSRL video capture is not integrated yet")
            env_cfg.model_path = str(self.cfg.actor.model.model_path)
            if backend_kind == "ray":
                env_cfg.local_rank = self.local_rank
        return build_dsrl_env_backend(
            env_type,
            cfg=env_cfg,
            num_envs=num_envs,
            seed_offset=self.rank,
            total_num_processes=self.world_size,
            worker_info=None,
            backend_kind=backend_kind,
        )

    def close_environments(self) -> None:
        extra_eval_envs = getattr(self, "extra_eval_envs", {})
        eval_env = getattr(self, "eval_env", None)
        train_env = getattr(self, "env", None)
        for group_name, extra_eval_env in list(extra_eval_envs.items()):
            extra_eval_env.close()
            del extra_eval_envs[group_name]
        if eval_env is not None:
            eval_env.close()
            self.eval_env = None
        if train_env is not None:
            train_env.close()
            self.env = None

    def _checkpoint_dir(self, global_step: int) -> Path:
        if global_step <= 0:
            raise ValueError(f"global_step must be > 0, got {global_step}")
        return self.checkpoint_root_dir / f"global_step_{global_step}"

    @staticmethod
    def _checkpoint_rank_path(checkpoint_dir: Path, rank: int) -> Path:
        return checkpoint_dir / f"rank_{rank}.pt"

    @staticmethod
    def _checkpoint_metadata_path(checkpoint_dir: Path) -> Path:
        return checkpoint_dir / "metadata.json"

    @staticmethod
    def _checkpoint_step(checkpoint_dir: Path) -> int:
        return checkpoint_step(checkpoint_dir)

    @classmethod
    def _latest_checkpoint_dir(cls, checkpoint_root: Path) -> Path | None:
        return latest_complete_checkpoint_dir(checkpoint_root)

    def _configure_checkpoint_identity(self, algorithm: str) -> None:
        if self.checkpoint_algorithm is not None:
            raise RuntimeError(
                "Checkpoint identity has already been configured for "
                f"{self.checkpoint_algorithm}"
            )
        self.checkpoint_algorithm = str(algorithm)
        self.checkpoint_config_identity = build_dsrl_config_identity(
            self.cfg,
            algorithm=self.checkpoint_algorithm,
        )
        self.checkpoint_config_signature = config_identity_signature(
            self.checkpoint_config_identity
        )

    def _checkpoint_validation_kwargs(self) -> dict[str, Any]:
        if (
            self.checkpoint_algorithm is None
            or self.checkpoint_config_signature is None
            or self.checkpoint_config_identity is None
        ):
            raise RuntimeError("Checkpoint identity has not been configured")
        return {
            "expected_algorithm": self.checkpoint_algorithm,
            "expected_task_suite": self.task_suite_name,
            "expected_task_id": self.task_id,
            "expected_world_size": self.world_size,
            "expected_config_signature": self.checkpoint_config_signature,
            "expected_config_identity": self.checkpoint_config_identity,
        }

    def _checkpoint_learner_semantics_metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "learner_semantics_version": DSRL_LEARNER_SEMANTICS_VERSION,
            "update_budget_semantics": DSRL_UPDATE_BUDGET_SEMANTICS,
            "dsrl_model_variant": self.dsrl_model_variant,
        }
        if hasattr(self, "multitask_replay_mode"):
            metadata["multitask_replay_mode"] = str(self.multitask_replay_mode)
        if hasattr(self, "awr_loss_mode"):
            metadata["awr_loss_mode"] = str(self.awr_loss_mode)
        return metadata

    def _validate_checkpoint_for_resume(
        self,
        checkpoint_dir: Path,
    ) -> dict[str, Any]:
        result: list[dict[str, Any] | None] = [None]
        if self.rank == 0:
            try:
                result[0] = {
                    "metadata": validate_checkpoint_dir(
                        checkpoint_dir,
                        **self._checkpoint_validation_kwargs(),
                    )
                }
            except Exception as exc:
                result[0] = {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(result, src=0)
        decision = result[0]
        if not isinstance(decision, dict):
            raise RuntimeError(
                "Rank 0 did not broadcast checkpoint validation metadata"
            )
        if "error" in decision:
            raise RuntimeError(
                "Checkpoint validation failed with "
                f"{decision.get('error_type')}: {decision['error']}"
            )
        metadata = decision.get("metadata")
        if not isinstance(metadata, dict):
            raise RuntimeError("Checkpoint validation result omitted metadata")
        return metadata

    def _resolve_dsrl_resume_dir(
        self,
        raw_resume_dir: Any,
        *,
        algorithm_label: str,
    ) -> Path | None:
        if raw_resume_dir is None:
            return None
        resume_text = str(raw_resume_dir).strip()
        if resume_text == "" or resume_text.lower() in {"none", "null"}:
            return None
        candidate = Path(resume_text).expanduser()
        checkpoint_dir, _ = resolve_checkpoint_dir(
            candidate,
            required=True,
            **self._checkpoint_validation_kwargs(),
        )
        if checkpoint_dir is None:
            raise FileNotFoundError(
                f"No {algorithm_label} checkpoint found under {candidate}"
            )
        return checkpoint_dir

    def _validate_resume_boundary(self, start_iter_idx: int) -> None:
        if start_iter_idx > self.max_iters:
            raise ValueError(
                "runner.max_iters must be >= resumed next_iter_idx, "
                f"got max_iters={self.max_iters}, next_iter_idx={start_iter_idx}"
            )

    def _atomic_commit_checkpoint(
        self,
        *,
        checkpoint_dir: Path,
        payload: dict[str, Any],
        log_prefix: str,
    ) -> bool:
        should_write, committed_metadata = prepare_checkpoint_write(
            checkpoint_dir,
            rank=self.rank,
            checkpoint_root=self.checkpoint_root_dir,
            validation_kwargs=self._checkpoint_validation_kwargs(),
            current_attempt_id=self.attempt_id,
        )
        if not should_write:
            if self.rank == 0:
                assert committed_metadata is not None
                print(
                    f"{log_prefix} already committed; skipping "
                    f"dir={checkpoint_dir} "
                    f"global_step={committed_metadata['global_step']}",
                    flush=True,
                )
            return False

        checkpoint_path = self._checkpoint_rank_path(checkpoint_dir, self.rank)
        atomic_torch_save(payload, checkpoint_path)
        write_rank_commit_marker(
            checkpoint_dir,
            self.rank,
            payload["metadata"],
        )

        commit_checkpoint_metadata(
            checkpoint_dir,
            rank=self.rank,
            checkpoint_root=self.checkpoint_root_dir,
            payload_metadata=payload["metadata"],
        )
        return True

    def _existing_checkpoint_is_committed(
        self,
        checkpoint_dir: Path,
        *,
        log_prefix: str,
    ) -> bool:
        metadata_path = self._checkpoint_metadata_path(checkpoint_dir)
        result: list[dict[str, Any] | None] = [None]
        if self.rank == 0:
            try:
                if not metadata_path.is_file():
                    result[0] = {"committed": False}
                else:
                    resolved_dir, metadata = resolve_checkpoint_dir(
                        checkpoint_dir,
                        required=True,
                        **self._checkpoint_validation_kwargs(),
                    )
                    if resolved_dir is None or metadata is None:
                        raise RuntimeError(
                            f"Committed checkpoint could not be resolved: {checkpoint_dir}"
                        )
                    committed_attempt_id = metadata.get("attempt_id")
                    if committed_attempt_id != self.attempt_id:
                        raise RuntimeError(
                            "Refusing to reuse a checkpoint from another attempt: "
                            f"checkpoint_attempt={committed_attempt_id!r}, "
                            f"current_attempt={self.attempt_id!r}"
                        )
                    result[0] = {"committed": True, "metadata": metadata}
            except Exception as exc:
                result[0] = {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(result, src=0)
        decision = result[0]
        if not isinstance(decision, dict):
            raise RuntimeError(
                "Rank 0 did not broadcast a checkpoint existence decision"
            )
        if "error" in decision:
            raise RuntimeError(
                f"Checkpoint existence check failed with {decision.get('error_type')}: "
                f"{decision['error']}"
            )
        if not bool(decision.get("committed")):
            return False
        metadata = decision.get("metadata")
        if not isinstance(metadata, dict):
            raise RuntimeError("Committed checkpoint decision omitted metadata")
        if self.rank == 0:
            print(
                f"{log_prefix} already committed; skipping dir={checkpoint_dir} "
                f"global_step={metadata['global_step']}",
                flush=True,
            )
        return True

    def _initialize_metric_logger(self, initial_step: int) -> None:
        if self.rank != 0:
            return
        if self.metric_logger is not None:
            raise RuntimeError("Metric logger has already been initialized")
        self.metric_logger = MetricLogger(self.cfg, initial_step=initial_step)

    def _print_eval_metrics(
        self,
        eval_metrics: dict[str, float],
        *,
        iter_idx: int,
        log_prefix: str,
    ) -> None:
        if self.rank != 0:
            return
        for success_rate_key in sorted(
            key for key in eval_metrics if key.endswith("/success_rate")
        ):
            metric_prefix = success_rate_key.removesuffix("/success_rate")
            total_trajectories = eval_metrics.get(
                f"{metric_prefix}/total_trajectories",
                0.0,
            )
            success_trajectories = eval_metrics.get(
                f"{metric_prefix}/success_trajectories",
                0.0,
            )
            success_rate = eval_metrics[success_rate_key]
            print(
                f"{log_prefix}[eval] iter={iter_idx} group={metric_prefix} "
                f"total_traj={total_trajectories:.0f} "
                f"success_traj={success_trajectories:.0f} "
                f"success={success_rate:.4f} success_rate={success_rate:.4f}",
                flush=True,
            )

    def _start_gpu_training_timing(self) -> torch.cuda.Event | None:
        if self.device.type != "cuda":
            return None
        with torch.cuda.device(self.device):
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        return start_event

    def _finish_gpu_training_timing(
        self,
        start_event: torch.cuda.Event | None,
    ) -> GpuTrainingTiming | None:
        if start_event is None:
            return None
        with torch.cuda.device(self.device):
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
        return start_event, end_event

    def _gpu_training_time_metrics(
        self,
        timings: list[GpuTrainingTiming],
    ) -> dict[str, float]:
        local_time_sec = 0.0
        if timings:
            timings[-1][1].synchronize()
            local_time_sec = (
                sum(
                    start_event.elapsed_time(end_event)
                    for start_event, end_event in timings
                )
                / 1000.0
            )

        if self.centralized_actor_learner:
            gpu_training_time_sec = local_time_sec
        else:
            max_time = torch.tensor(
                local_time_sec, dtype=torch.float64, device=self.device
            )
            dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
            gpu_training_time_sec = float(max_time.item())
        self.gpu_training_time_attempt_cumulative_sec += gpu_training_time_sec
        self.gpu_training_time_cumulative_sec += gpu_training_time_sec
        return {
            "gpu_training_time_sec": gpu_training_time_sec,
            "gpu_training_time_attempt_cumulative_sec": (
                self.gpu_training_time_attempt_cumulative_sec
            ),
            "gpu_training_time_cumulative_sec": self.gpu_training_time_cumulative_sec,
        }

    def _restore_gpu_training_time_from_checkpoint(
        self,
        payload: dict[str, Any],
        *,
        checkpoint_path: Path,
    ) -> bool:
        timing_semantics = payload.get("gpu_training_time_semantics")
        raw_cumulative_sec = payload.get("gpu_training_time_cumulative_sec")
        if timing_semantics is None and raw_cumulative_sec is None:
            self.gpu_training_time_cumulative_sec = 0.0
            if self.rank == 0:
                print(
                    "[noray][dsrl][resume] legacy checkpoint has no GPU "
                    f"training-time metadata: {checkpoint_path}",
                    flush=True,
                )
            return False
        if timing_semantics != GPU_TRAINING_TIME_SEMANTICS:
            raise ValueError(
                "checkpoint GPU training-time semantics mismatch: "
                f"checkpoint={timing_semantics!r}, "
                f"expected={GPU_TRAINING_TIME_SEMANTICS!r}, "
                f"checkpoint_path={checkpoint_path}"
            )
        if raw_cumulative_sec is None:
            raise ValueError(
                "gpu_training_time_cumulative_sec is missing from "
                f"checkpoint={checkpoint_path}"
            )
        cumulative_sec = float(raw_cumulative_sec)
        if not math.isfinite(cumulative_sec) or cumulative_sec < 0.0:
            raise ValueError(
                "gpu_training_time_cumulative_sec must be finite and >= 0, "
                f"got {raw_cumulative_sec!r} in {checkpoint_path}"
            )
        self.gpu_training_time_cumulative_sec = cumulative_sec
        return True

    @staticmethod
    def _module(module: torch.nn.Module) -> torch.nn.Module:
        return module.module if hasattr(module, "module") else module

    def _reduce_update_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        if self.centralized_actor_learner:
            return metrics
        return _reduce_mean_dict(metrics, self.device)

    def _rollout_progress_path(self, mode: str) -> Path:
        if mode == "train":
            progress_name = "train"
        else:
            self._validate_eval_group_name(mode)
            progress_name = mode
        return self.log_path / f"{progress_name}_progress.json"

    def _emit_rollout_progress(
        self,
        *,
        mode: str,
        chunks_completed: int,
        total_chunks: int,
        stats: torch.Tensor,
        started_at: float,
        force: bool = False,
    ) -> None:
        if self.rank != 0:
            return
        if (
            self.rollout_heartbeat_interval_chunks <= 0
            and self.rollout_heartbeat_interval_seconds <= 0.0
        ):
            return
        if total_chunks <= 0:
            raise ValueError(f"total_chunks must be > 0, got {total_chunks}")

        now_monotonic = time.monotonic()
        due_by_chunk = chunks_completed == 1 or chunks_completed == total_chunks
        if (
            self.rollout_heartbeat_interval_chunks > 0
            and chunks_completed > 0
            and chunks_completed % self.rollout_heartbeat_interval_chunks == 0
        ):
            due_by_chunk = True

        due_by_time = False
        last_heartbeat = self._last_rollout_heartbeat_monotonic.get(mode)
        if (
            self.rollout_heartbeat_interval_seconds > 0.0
            and chunks_completed > 0
            and last_heartbeat is not None
            and now_monotonic - last_heartbeat
            >= self.rollout_heartbeat_interval_seconds
        ):
            due_by_time = True

        if not force and not due_by_chunk and not due_by_time:
            return

        env_steps_completed = int(round(float(stats[1].item())))
        done_count = int(round(float(stats[2].item())))
        success_count = int(round(float(stats[3].item())))
        elapsed_sec = max(now_monotonic - started_at, 0.0)
        progress_pct = 100.0 * float(chunks_completed) / float(total_chunks)
        if self.write_rollout_progress_files:
            payload = {
                "mode": mode,
                "status": (
                    "complete" if chunks_completed >= total_chunks else "running"
                ),
                "chunks_completed": int(chunks_completed),
                "total_chunks": int(total_chunks),
                "progress_pct": float(progress_pct),
                "env_steps_completed": int(env_steps_completed),
                "done_count": int(done_count),
                "success_count": int(success_count),
                "elapsed_sec": float(elapsed_sec),
                "timestamp": int(time.time()),
            }
            progress_path = self._rollout_progress_path(mode)
            tmp_path = progress_path.with_suffix(progress_path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8"
            )
            tmp_path.replace(progress_path)
        self._last_rollout_heartbeat_monotonic[mode] = now_monotonic
        print(
            f"{self.rollout_progress_log_prefix}[progress] mode={mode} "
            f"chunk={chunks_completed}/{total_chunks} pct={progress_pct:.1f} "
            f"env_steps={env_steps_completed} done={done_count} success={success_count} "
            f"elapsed_sec={elapsed_sec:.1f}",
            flush=True,
        )

    def _save_checkpoint(self, *, iter_idx: int, save_reason: str) -> None:
        raise NotImplementedError(
            "Concrete DSRL algorithms must implement atomic checkpoint saving"
        )

    def _prepare_checkpoint_boundary(self) -> int:
        if not hasattr(self.replay_buffer, "discard_pending"):
            raise AttributeError(
                "Replay buffer must expose discard_pending() for checkpoints"
            )
        discarded = int(self.replay_buffer.discard_pending())

        self._train_obs = None
        self._train_dsrl_states = None
        self._train_prefix = None
        self._train_episode_steps_by_env.zero_()
        if not hasattr(self.env, "reset_scheduler_state_dict"):
            raise AttributeError(
                "Train environment must expose reset_scheduler_state_dict() for checkpoints"
            )
        train_scheduler_state = self.env.reset_scheduler_state_dict()
        eval_scheduler_states: dict[str, Any] = {}
        eval_env = getattr(self, "eval_env", None)
        if eval_env is not None:
            if not hasattr(eval_env, "reset_scheduler_state_dict"):
                raise AttributeError(
                    "Eval environment must expose reset_scheduler_state_dict() "
                    "for checkpoints"
                )
            eval_scheduler_states[self.eval_metric_prefix] = (
                eval_env.reset_scheduler_state_dict()
            )
        for group_name, extra_eval_env in getattr(
            self,
            "extra_eval_envs",
            {},
        ).items():
            if not hasattr(extra_eval_env, "reset_scheduler_state_dict"):
                raise AttributeError(
                    f"Eval environment {group_name!r} must expose "
                    "reset_scheduler_state_dict() for checkpoints"
                )
            eval_scheduler_states[group_name] = (
                extra_eval_env.reset_scheduler_state_dict()
            )
        if eval_scheduler_states:
            self._checkpoint_environment_state = {
                "schema": "dsrl_reset_schedulers_v2",
                "train": train_scheduler_state,
                "eval_groups": eval_scheduler_states,
            }
        else:
            self._checkpoint_environment_state = train_scheduler_state
        return discarded

    def _restore_checkpoint_boundary(self, environment_state: Any) -> None:
        if environment_state is None:
            raise KeyError("environment_state missing from checkpoint payload")
        if not hasattr(self.env, "load_reset_scheduler_state_dict"):
            raise AttributeError(
                "Train environment must expose load_reset_scheduler_state_dict() for resume"
            )
        schema = (
            environment_state.get("schema")
            if isinstance(environment_state, dict)
            else None
        )
        if schema is None:
            self.env.load_reset_scheduler_state_dict(environment_state)
        elif schema == "dsrl_reset_schedulers_v2":
            train_scheduler_state = environment_state.get("train")
            eval_scheduler_states = environment_state.get("eval_groups")
            if train_scheduler_state is None:
                raise KeyError("train scheduler state missing from checkpoint payload")
            if not isinstance(eval_scheduler_states, dict):
                raise TypeError("checkpoint eval scheduler states must be a mapping")

            eval_envs: dict[str, Any] = {}
            if self.eval_env is not None:
                eval_envs[self.eval_metric_prefix] = self.eval_env
            eval_envs.update(self.extra_eval_envs)
            if eval_scheduler_states.keys() != eval_envs.keys():
                raise ValueError(
                    "checkpoint eval scheduler groups mismatch: "
                    f"{sorted(eval_scheduler_states)} != {sorted(eval_envs)}"
                )

            self.env.load_reset_scheduler_state_dict(train_scheduler_state)
            for group_name, eval_group_env in eval_envs.items():
                if not hasattr(eval_group_env, "load_reset_scheduler_state_dict"):
                    raise AttributeError(
                        f"Eval environment {group_name!r} must expose "
                        "load_reset_scheduler_state_dict() for resume"
                    )
                eval_group_env.load_reset_scheduler_state_dict(
                    eval_scheduler_states[group_name]
                )
        else:
            raise ValueError(f"Unsupported environment state schema: {schema!r}")
        self._train_obs = None
        self._train_dsrl_states = None
        self._train_prefix = None

    @staticmethod
    def _validate_checkpoint_boundary_metadata(metadata: Any) -> None:
        if not isinstance(metadata, dict):
            raise TypeError("checkpoint payload metadata must be a mapping")
        if metadata.get("environment_boundary") != "reset":
            raise ValueError(
                "Checkpoint does not declare the required clean reset boundary"
            )

    def _checkpoint_environment_state_dict(self) -> dict[str, Any]:
        if self._checkpoint_environment_state is None:
            raise RuntimeError(
                "Checkpoint boundary was not prepared before serializing environment state"
            )
        return copy.deepcopy(self._checkpoint_environment_state)

    @staticmethod
    def _to_uint8_hwc(img: Any) -> np.ndarray:
        if isinstance(img, torch.Tensor):
            arr = img.detach().cpu().numpy()
        else:
            arr = np.asarray(img)

        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))

        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            if arr.max() <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        return arr

    @staticmethod
    def _render_overlay_frame(main_image: Any, action: Any) -> np.ndarray:
        frame = np.flipud(DSRLBaseRunner._to_uint8_hwc(main_image)).copy()
        pil = Image.fromarray(frame)
        draw = ImageDraw.Draw(pil)
        font = ImageFont.load_default()

        if isinstance(action, torch.Tensor):
            action_np = (
                action.detach().to(dtype=torch.float32).cpu().numpy().reshape(-1)
            )
        else:
            action_np = np.asarray(action, dtype=np.float32).reshape(-1)
        action_text = "[" + ", ".join(f"{v:+.2f}" for v in action_np.tolist()) + "]"
        text = f"action: {action_text}"
        _, _, _, text_h = draw.textbbox((0, 0), text, font=font)
        y = max(0, frame.shape[0] - text_h - 8)
        draw.text((8, y), text, fill=(255, 255, 255), font=font)
        return np.asarray(pil)

    @staticmethod
    def _instruction_to_slug(instruction: str) -> str:
        slug = "".join(ch if ch.isalnum() else "_" for ch in str(instruction).strip())
        slug = "_".join(part for part in slug.split("_") if part)
        return (slug or "task")[:80]

    def _init_video_buffers(self, num_envs: int) -> dict[str, Any]:
        return {
            "frames_by_env": [[] for _ in range(num_envs)],
            "instructions_by_env": ["" for _ in range(num_envs)],
        }

    def _next_video_traj_id(self) -> int:
        traj_id = int(self._video_traj_counter)
        self._video_traj_counter += 1
        return traj_id

    def _save_single_video(
        self,
        frames: list[np.ndarray],
        instruction: str,
        success: bool,
        mode: str,
    ) -> None:
        base_dir_str = (
            self.eval_video_base_dir if mode == "eval" else self.rollout_video_base_dir
        )
        if not base_dir_str or not frames:
            return

        base_dir = Path(base_dir_str)
        base_dir.mkdir(parents=True, exist_ok=True)

        traj_id = self._next_video_traj_id()
        instruction_slug = self._instruction_to_slug(instruction)
        status = "success" if success else "fail"
        out_path = base_dir / f"traj_{traj_id:04d}_{instruction_slug}_{status}.mp4"
        imageio.mimsave(str(out_path), frames, fps=15)

    def _append_and_maybe_flush_videos(
        self,
        video_buffers: dict[str, Any],
        obs_list: list[dict[str, Any]],
        chunk_actions: torch.Tensor,
        chunk_terminations: torch.Tensor,
        chunk_truncations: torch.Tensor,
        mode: str,
    ) -> None:
        frames_by_env: list[list[np.ndarray]] = video_buffers["frames_by_env"]
        instructions_by_env: list[str] = video_buffers["instructions_by_env"]

        for step_idx, step_obs in enumerate(obs_list):
            main_images = step_obs.get("main_images")
            task_descs = step_obs.get("task_descriptions")
            if main_images is None or task_descs is None:
                continue

            step_actions = chunk_actions[:, step_idx]
            for env_idx in range(len(frames_by_env)):
                if not instructions_by_env[env_idx]:
                    instructions_by_env[env_idx] = str(task_descs[env_idx])

                frame = self._render_overlay_frame(
                    main_image=main_images[env_idx],
                    action=step_actions[env_idx],
                )
                frames_by_env[env_idx].append(frame)

                terminated = _to_bool(chunk_terminations[env_idx, step_idx])
                truncated = _to_bool(chunk_truncations[env_idx, step_idx])
                if terminated or truncated:
                    is_success = terminated and (not truncated)
                    print(
                        f"[noray][ddp] Flushing video for env_idx={env_idx} success={is_success}",
                    )
                    self._save_single_video(
                        frames=frames_by_env[env_idx],
                        instruction=instructions_by_env[env_idx],
                        success=is_success,
                        mode=mode,
                    )
                    frames_by_env[env_idx].clear()
                    instructions_by_env[env_idx] = ""

    def _actor_observation(
        self,
        states: torch.Tensor,
        pixels: torch.Tensor | None,
    ) -> ActorObservation:
        if pixels is not None:
            raise ValueError("The current DSRL model variant does not consume pixels")
        return states.to(self.device)

    def _actor_observation_from_transitions(
        self,
        transitions: list[Transition],
        *,
        next_observation: bool = False,
    ) -> ActorObservation:
        state_field = "next_state" if next_observation else "state"
        states = torch.stack(
            [getattr(transition, state_field) for transition in transitions],
            dim=0,
        )
        return self._actor_observation(states, None)

    @staticmethod
    def _index_actor_observation(
        observation: ActorObservation,
        index: torch.Tensor,
    ) -> ActorObservation:
        if isinstance(observation, torch.Tensor):
            return observation[index]
        return {key: value[index] for key, value in observation.items()}

    def _sample_noise_policy(
        self, observation: ActorObservation, deterministic: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"{type(self).__name__} must implement _sample_noise_policy()"
        )

    def _actor_mean_for_metrics(self, actor_mean: torch.Tensor) -> torch.Tensor:
        return actor_mean

    def _noise_to_policy_noise(self, noise_latent: torch.Tensor) -> torch.Tensor:
        if self.dsrl_noise_layout == "full_chunk":
            return noise_latent.reshape(-1, self.chunk_size, self.max_action_dim)
        if self.dsrl_noise_layout == "repeat_single":
            repeated = noise_latent.reshape(-1, 1, self.dsrl_single_noise_dim).repeat(
                1, self.dsrl_noise_repeat_horizon, 1
            )
            return repeated
        raise RuntimeError(f"Unsupported dsrl_noise_layout={self.dsrl_noise_layout}")

    def _on_rollout_start(self, *, mode: str) -> None:
        del mode

    def _on_rollout_chunk_transitions(
        self,
        *,
        mode: str,
        transitions: list[Transition],
    ) -> None:
        del mode, transitions

    def _collect_rollouts(
        self,
        env,
        total_chunks: int,
        deterministic: bool,
        save_video: bool,
        mode: str,
        reset_id_logger: ParallelEnvResetIdLogger | None = None,
        trajectory_outcome_logger: ParallelEnvTrajectoryOutcomeLogger | None = None,
        reset_state_ids: list[int] | None = None,
        stop_when_all_envs_done: bool = False,
        preserve_train_state: bool = True,
        notify_rollout_hooks: bool = True,
        reduce_metrics: bool = True,
        show_progress: bool = True,
        event_task_id: int | None = None,
        enable_event_logging: bool = True,
    ) -> tuple[list[Transition], dict[str, float]]:
        if reset_state_ids is not None and len(reset_state_ids) != env.num_envs:
            raise ValueError(
                "reset_state_ids must contain one seed per environment, "
                f"got {len(reset_state_ids)} vs {env.num_envs}"
            )
        exact_episode_mode = reset_state_ids is not None or stop_when_all_envs_done
        if exact_episode_mode and preserve_train_state:
            raise ValueError(
                "Exact episode collection requires preserve_train_state=False"
            )
        if not enable_event_logging:
            reset_id_logger = None
            trajectory_outcome_logger = None
        else:
            if reset_id_logger is None:
                reset_id_logger = (
                    self.eval_reset_id_logger
                    if mode.startswith("eval")
                    else self.rollout_reset_id_logger
                )
            if trajectory_outcome_logger is None:
                trajectory_outcome_logger = (
                    self.eval_trajectory_outcome_logger
                    if mode.startswith("eval")
                    else self.rollout_trajectory_outcome_logger
                )
        self._on_rollout_start(mode=mode)
        if (
            mode == "train"
            and preserve_train_state
            and self._train_obs is not None
            and self._train_dsrl_states is not None
            and self._train_prefix is not None
        ):
            obs = self._train_obs
            current_dsrl_states = self._train_dsrl_states
            current_prefix = self._train_prefix
        else:
            obs, reset_info = env.reset(reset_state_ids=reset_state_ids)
            if reset_id_logger is not None:
                reset_id_logger.log_info(reset_info, chunk_idx=None, step_idx=None)
            current_prefix = self.generator.obs_to_prefix(obs)
            current_dsrl_states = self.generator.prefix_to_dsrl_state(
                current_prefix
            ).float()

        if mode == "train" and not self._train_instruction_logged:
            if self.rank == 0:
                if "task_descriptions" not in obs:
                    raise KeyError(
                        "Expected obs['task_descriptions'] when logging train instruction"
                    )
                task_descriptions = obs["task_descriptions"]
                if len(task_descriptions) == 0:
                    raise ValueError(
                        "obs['task_descriptions'] is empty when logging train instruction"
                    )
                train_instruction = str(task_descriptions[0])
                print(
                    f"[noray][dsrl][train-start] task_instruction={train_instruction}",
                    flush=True,
                )
            self._train_instruction_logged = True

        transitions: list[Transition] = []
        video_buffers: dict[str, Any] | None = None
        if save_video:
            video_buffers = self._init_video_buffers(env.num_envs)

        stats = torch.zeros(5, dtype=torch.float64)
        # [return_sum, step_count_running, done_count, success_count, done_length_sum]
        if mode == "train":
            episode_steps_by_env = self._train_episode_steps_by_env.clone()
        else:
            episode_steps_by_env = torch.zeros(env.num_envs, dtype=torch.int64)
        noise_sum = 0.0
        noise_sq_sum = 0.0
        noise_count = 0
        actor_mean_sum = 0.0
        actor_mean_sq_sum = 0.0
        actor_logstd_sum = 0.0
        actor_logstd_sq_sum = 0.0
        actor_stat_count = 0

        if total_chunks <= 0:
            raise ValueError(f"total_chunks must be > 0, got {total_chunks}")
        progress_bar = tqdm(
            total=total_chunks,
            desc="rollout[dsrl]",
            disable=self.rank != 0 or not show_progress,
            leave=False,
        )
        rollout_started_at = time.monotonic()
        completed_envs = torch.zeros(env.num_envs, dtype=torch.bool)

        for chunk_idx in range(total_chunks):
            active_envs = torch.logical_not(completed_envs)
            with torch.no_grad():
                dsrl_states = current_dsrl_states
                actor_observation = self._actor_observation(dsrl_states, None)
                actor_sample_result = self._sample_noise_policy(
                    actor_observation,
                    deterministic=deterministic,
                )
                noise_latent, old_logprob, _, actor_mean, actor_logstd = (
                    actor_sample_result
                )
                policy_noise = self._noise_to_policy_noise(noise_latent)
                chunk_actions = self.generator.prefix_to_action_chunks(
                    current_prefix,
                    policy_noise=policy_noise,
                )

            chunk_actions = chunk_actions[:, : self.num_execute_steps]
            (
                obs_list,
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                infos_list,
            ) = env.chunk_step(
                chunk_actions,
                observation_mode="all" if save_video else self.chunk_observation_mode,
                is_skip=completed_envs if stop_when_all_envs_done else None,
                autoreset=not stop_when_all_envs_done,
            )
            if reset_id_logger is not None or trajectory_outcome_logger is not None:
                for step_idx, step_info in enumerate(infos_list):
                    if trajectory_outcome_logger is not None:
                        trajectory_outcome_logger.log_step(
                            step_info,
                            terminations_by_env=[
                                bool(value)
                                for value in chunk_terminations[:, step_idx]
                                .detach()
                                .cpu()
                                .tolist()
                            ],
                            truncations_by_env=[
                                bool(value)
                                for value in chunk_truncations[:, step_idx]
                                .detach()
                                .cpu()
                                .tolist()
                            ],
                            chunk_idx=chunk_idx,
                            step_idx=step_idx,
                        )
                    if reset_id_logger is not None:
                        reset_id_logger.log_info(
                            step_info,
                            chunk_idx=chunk_idx,
                            step_idx=step_idx,
                        )
            next_obs = obs_list[-1]
            next_prefix = self.generator.obs_to_prefix(next_obs)
            next_dsrl_states = self.generator.prefix_to_dsrl_state(next_prefix)
            next_dsrl_states = next_dsrl_states.float()

            if save_video and video_buffers is not None:
                self._append_and_maybe_flush_videos(
                    video_buffers=video_buffers,
                    obs_list=obs_list,
                    chunk_actions=chunk_actions,
                    chunk_terminations=chunk_terminations,
                    chunk_truncations=chunk_truncations,
                    mode=mode,
                )

            chunk_sum_rewards = chunk_rewards.sum(dim=1).float().cpu()
            done_events = torch.logical_or(chunk_terminations, chunk_truncations)
            dones = done_events.any(dim=1).float().cpu()
            success = (
                torch.logical_and(
                    chunk_terminations.any(dim=1),
                    torch.logical_not(chunk_truncations.any(dim=1)),
                )
                .float()
                .cpu()
            )

            # Count only actually executed sub-steps in this chunk.
            # With done-in-chunk skipping, trailing skipped steps should not contribute to length stats.
            done_int = done_events.to(dtype=torch.int64)
            first_done_idx = torch.argmax(done_int, dim=1)
            executed_steps = torch.where(
                done_events.any(dim=1),
                first_done_idx + 1,
                torch.full_like(first_done_idx, fill_value=done_events.shape[1]),
            )
            if stop_when_all_envs_done:
                executed_steps = torch.where(
                    active_envs,
                    executed_steps,
                    torch.zeros_like(executed_steps),
                )
            episode_steps_by_env += executed_steps

            done_mask = done_events.any(dim=1)
            done_length_sum = int(episode_steps_by_env[done_mask].sum().item())
            episode_steps_by_env[done_mask] = 0

            stats[0] += float(chunk_sum_rewards.sum().item())
            stats[1] += float(executed_steps.sum().item())
            stats[2] += float(dones.sum().item())
            stats[3] += float(success.sum().item())
            stats[4] += float(done_length_sum)

            active_device = active_envs.to(device=noise_latent.device)
            active_noise = noise_latent[active_device]
            active_actor_mean = self._actor_mean_for_metrics(actor_mean)[active_device]
            active_actor_logstd = actor_logstd[active_device]
            noise_sum += float(active_noise.sum().item())
            noise_sq_sum += float((active_noise * active_noise).sum().item())
            noise_count += int(active_noise.numel())

            actor_mean_sum += float(active_actor_mean.sum().item())
            actor_mean_sq_sum += float(
                (active_actor_mean * active_actor_mean).sum().item()
            )
            actor_logstd_sum += float(active_actor_logstd.sum().item())
            actor_logstd_sq_sum += float(
                (active_actor_logstd * active_actor_logstd).sum().item()
            )
            actor_stat_count += int(active_actor_mean.numel())

            old_logprob_cpu = old_logprob.detach().cpu().float()
            action_cpu = noise_latent.detach().cpu().float()
            chunk_transitions: list[Transition] = []
            for idx in range(dsrl_states.shape[0]):
                if not bool(active_envs[idx]):
                    continue
                transition = Transition(
                    state=dsrl_states[idx].clone(),
                    next_state=next_dsrl_states[idx].clone(),
                    action=action_cpu[idx].clone(),
                    old_logprob=old_logprob_cpu[idx].clone(),
                    reward=chunk_sum_rewards[idx].clone(),
                    done=dones[idx].clone(),
                    success=bool(success[idx].item()),
                    env_id=idx,
                    task_id=-1 if event_task_id is None else int(event_task_id),
                )
                transitions.append(transition)
                chunk_transitions.append(transition)

            if notify_rollout_hooks:
                self._on_rollout_chunk_transitions(
                    mode=mode,
                    transitions=chunk_transitions,
                )

            if stop_when_all_envs_done:
                completed_envs = torch.logical_or(completed_envs, done_mask.cpu())

            current_dsrl_states = next_dsrl_states
            current_prefix = next_prefix

            obs = next_obs
            progress_bar.update(1)
            if show_progress:
                self._emit_rollout_progress(
                    mode=mode,
                    chunks_completed=chunk_idx + 1,
                    total_chunks=total_chunks,
                    stats=stats,
                    started_at=rollout_started_at,
                )
            if stop_when_all_envs_done and bool(completed_envs.all()):
                break

        progress_bar.close()
        if stop_when_all_envs_done and not bool(completed_envs.all()):
            incomplete = torch.nonzero(
                ~completed_envs, as_tuple=False
            ).flatten().tolist()
            raise RuntimeError(
                f"Exact rollout exceeded {total_chunks} chunks; "
                f"incomplete_env_ids={incomplete}"
            )

        if mode == "train" and preserve_train_state:
            self._train_obs = obs
            self._train_dsrl_states = current_dsrl_states
            self._train_prefix = current_prefix
            self._train_episode_steps_by_env = episode_steps_by_env.clone()

        stats = stats.to(self.device)
        if reduce_metrics:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        rollout_aux_stats = torch.tensor(
            [
                noise_sum,
                noise_sq_sum,
                float(noise_count),
                actor_mean_sum,
                actor_mean_sq_sum,
                actor_logstd_sum,
                actor_logstd_sq_sum,
                float(actor_stat_count),
            ],
            dtype=torch.float64,
            device=self.device,
        )
        if reduce_metrics:
            dist.all_reduce(rollout_aux_stats, op=dist.ReduceOp.SUM)

        noise_sum = float(rollout_aux_stats[0].item())
        noise_sq_sum = float(rollout_aux_stats[1].item())
        noise_count = int(rollout_aux_stats[2].item())
        actor_mean_sum = float(rollout_aux_stats[3].item())
        actor_mean_sq_sum = float(rollout_aux_stats[4].item())
        actor_logstd_sum = float(rollout_aux_stats[5].item())
        actor_logstd_sq_sum = float(rollout_aux_stats[6].item())
        actor_stat_count = int(rollout_aux_stats[7].item())

        done_count = max(float(stats[2].item()), 1.0)
        step_count = max(float(stats[1].item()), 1.0)
        noise_denom = float(max(noise_count, 1))
        actor_stat_denom = float(max(actor_stat_count, 1))
        noise_mean = noise_sum / noise_denom
        noise_var = max(noise_sq_sum / noise_denom - noise_mean * noise_mean, 0.0)
        actor_mean_mean = actor_mean_sum / actor_stat_denom
        actor_mean_var = max(
            actor_mean_sq_sum / actor_stat_denom - actor_mean_mean * actor_mean_mean,
            0.0,
        )
        actor_logstd_mean = actor_logstd_sum / actor_stat_denom
        actor_logstd_var = max(
            actor_logstd_sq_sum / actor_stat_denom
            - actor_logstd_mean * actor_logstd_mean,
            0.0,
        )
        metrics = {
            "return_per_step": float(stats[0].item() / step_count),
            "return_per_traj_running": float(stats[0].item() / done_count),
            "average_length_running": float(stats[1].item() / done_count),
            "average_length": float(stats[4].item() / done_count),
            "success_rate": float(stats[3].item() / done_count),
            "total_trajectories": float(stats[2].item()),
            "success_trajectories": float(stats[3].item()),
            "noise_latent_mean": float(noise_mean),
            "noise_latent_std": float(np.sqrt(noise_var)),
            "actor_mean_mean": float(actor_mean_mean),
            "actor_mean_std": float(np.sqrt(actor_mean_var)),
            "actor_logstd_mean": float(actor_logstd_mean),
            "actor_logstd_std": float(np.sqrt(actor_logstd_var)),
        }
        return transitions, metrics

    def _evaluate_env(
        self,
        *,
        env,
        metric_prefix: str,
        mode: str,
        reset_id_logger: ParallelEnvResetIdLogger | None,
        trajectory_outcome_logger: ParallelEnvTrajectoryOutcomeLogger | None,
    ) -> dict[str, float]:
        transitions, rollout_metrics = self._collect_rollouts(
            env=env,
            total_chunks=self.eval_chunks_per_iter,
            deterministic=True,
            save_video=self.save_eval_video,
            mode=mode,
            reset_id_logger=reset_id_logger,
            trajectory_outcome_logger=trajectory_outcome_logger,
        )
        del transitions
        return {
            f"{metric_prefix}/{key}": value for key, value in rollout_metrics.items()
        }

    def _evaluate(self) -> dict[str, float]:
        assert self.eval_env is not None
        metrics = self._evaluate_env(
            env=self.eval_env,
            metric_prefix=self.eval_metric_prefix,
            mode=self.eval_metric_prefix,
            reset_id_logger=self.eval_reset_id_logger,
            trajectory_outcome_logger=self.eval_trajectory_outcome_logger,
        )
        for group_name, group_env in self.extra_eval_envs.items():
            metrics.update(
                self._evaluate_env(
                    env=group_env,
                    metric_prefix=group_name,
                    mode=group_name,
                    reset_id_logger=self.extra_eval_reset_id_loggers[group_name],
                    trajectory_outcome_logger=(
                        self.extra_eval_trajectory_outcome_loggers[group_name]
                    ),
                )
            )
        return metrics
