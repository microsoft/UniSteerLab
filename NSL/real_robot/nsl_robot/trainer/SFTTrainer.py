"""Policy SFT training with model-owned data conversion, losses and optimizers."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from nsl_robot.config import cfg_get

try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None
from loguru import logger
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nsl_robot.dataset.dataset import FinetuneDataset
from nsl_robot.dataset.sampling import DistributedWeightedSampler, FinetuneSampleDataset
from nsl_robot.dataset.sft import build_sft_dataset, sft_collator, sft_sample_view
from nsl_robot.dataset.ownership import load_ownership
from nsl_robot.dataset.rollouts import directories
from nsl_robot.dataset.trajectory import is_trajectory_dir
from nsl_robot.model.OpenPi.openpi_common import sync_normal_policy_horizon
from nsl_robot.model.OpenPi.flow_loss import valid_time_mean
from nsl_robot.model.adapter_base import PolicyAdapterBase
from nsl_robot.model.policy_adapter import build_policy_adapter
from nsl_robot.model.policy_config import resolve_policy_type
from nsl_robot.utils.optim import optimizer_to


def _register_omegaconf_resolvers() -> None:
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)


def _ensure_dir(path: str | Path) -> str:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return str(out)


def _checkpoint_step(path: str | Path) -> int:
    match = re.fullmatch(r"step(\d+)\.pt", Path(path).name)
    return int(match.group(1)) if match is not None else -1


def _snapshot_to_cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _snapshot_to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_to_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_to_cpu_tree(item) for item in value)
    return value


@dataclass
class SFTModeConfig:
    mode: str
    max_updates_total: int
    max_epochs: int
    updates_per_rollout: int
    eval_interval: int
    eval_batches: int

    @classmethod
    def from_cfg(cls, cfg: Any) -> "SFTModeConfig":
        mode = str(cfg_get(cfg, "mode", "offline")).lower()
        result = cls(
            mode=mode,
            max_updates_total=int(
                cfg_get(cfg, "max_updates_total", cfg_get(cfg, "n_updates", 2000))
            ),
            max_epochs=max(0, int(cfg_get(cfg, "max_epochs", 0))),
            updates_per_rollout=int(cfg_get(cfg, "updates_per_rollout", 200)),
            eval_interval=int(cfg_get(cfg, "eval_interval", 0)),
            eval_batches=int(cfg_get(cfg, "eval_batches", 20)),
        )
        if result.mode not in {"online", "offline"}:
            raise ValueError(f"Unsupported SFT mode: {result.mode!r}")
        if result.mode == "online" and result.max_epochs > 0:
            raise ValueError("max_epochs is only supported for offline policy SFT")
        return result


class SFTTrainer:
    def __init__(self, cfg: Any):
        _register_omegaconf_resolvers()
        self.cfg = cfg
        with open_dict(cfg):
            cfg.setdefault("model_parameter_dtype", "float32")
            cfg.setdefault("train_vlm", True)
            cfg.setdefault("freeze_vision_encoder", False)
            if resolve_policy_type(cfg) == "smolvla":
                cfg.setdefault("smolvla", {})
                cfg.smolvla.setdefault("train_state_proj", True)
        self.last_loss = None
        self.mode_cfg = SFTModeConfig.from_cfg(cfg)
        sync_normal_policy_horizon(self.cfg)

        self.ds_train: Optional[FinetuneDataset] = None
        self.ds_val: Optional[FinetuneDataset] = None
        self.train_dataset: Optional[FinetuneSampleDataset] = None
        self.val_dataset: Optional[FinetuneSampleDataset] = None
        self.train_sampler: Optional[Any] = None
        self.train_dataloader: Optional[DataLoader] = None
        self.val_dataloader: Optional[DataLoader] = None

        self.policy_type = resolve_policy_type(self.cfg)
        self.adapter: Optional[PolicyAdapterBase] = None
        self.model: Optional[torch.nn.Module] = None
        self.base_model: Optional[torch.nn.Module] = None
        self.action_optimizer: Optional[torch.optim.Optimizer] = None
        self.action_lr_scheduler = None
        self.trainable_parameters: list[torch.nn.Parameter] = []

        self.cnt_batch = 0
        self.cnt_update = 0
        self.cnt_epoch = 0
        self.wandb_id = None
        self.current_checkpoint_path = ""
        self.async_checkpoint_save = False
        self._checkpoint_save_thread: Optional[threading.Thread] = None
        self._checkpoint_save_error: Exception | None = None
        self._checkpoint_save_path = ""

        self.online_replay_traj_dirs: list[str] = []
        self.dagger_offline_source_traj_dirs: list[str] = []

        self._dataset_initialized = False
        self._model_initialized = False

        self._setup_hardware()
        self._auto_batchsize()
        self._setup_params()
        self._setup_resume()
        self._setup_wandb()

        if self.mode_cfg.mode == "online":
            logger.info("Online mode: eagerly loading trainer state before first rollout.")
            self._ensure_initialized()

        if self.main_rank:
            logger.info(f"{self.policy_type} SFTTrainer initialization complete.")

    def _setup_hardware(self) -> None:
        cfg = self.cfg
        self.gpu_id = int(cfg_get(cfg, "gpu_id", 0))
        self.multi_gpu = bool(cfg_get(cfg, "multi_gpu", False))
        self.world_size = 1
        self.local_rank = 0
        self.global_rank = 0
        self.local_world_size = 1
        self.group_rank = 0

        if self.multi_gpu:
            import torch.distributed as dist

            self.global_rank = int(os.environ["RANK"])
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
            self.world_size = int(os.environ["WORLD_SIZE"])
            self.group_rank = int(os.environ.get("GROUP_RANK", 0))
            self.gpu_id = self.local_rank
            torch.cuda.set_device(self.local_rank)
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl", init_method="env://", timeout=timedelta(hours=6)
                )

        self.device = torch.device(f"cuda:{self.gpu_id}" if torch.cuda.is_available() else "cpu")
        if not self.multi_gpu and cfg_get(cfg, "device"):
            self.device = torch.device(cfg.device)
            if self.device.type == "cuda":
                if self.device.index is not None:
                    self.gpu_id = self.device.index
                self.device = torch.device("cuda", self.gpu_id)
        self.main_rank = (not self.multi_gpu) or (self.global_rank == 0)
        if not self.main_rank:
            logger.remove()

        if self.device.type == "cuda":
            self.gpu_memory_gb = torch.cuda.get_device_properties(self.gpu_id).total_memory / (
                1024**3
            )
        else:
            self.gpu_memory_gb = 0.0
        logger.info(f"Using device {self.device} | vram={self.gpu_memory_gb:.1f}GB")

    def _auto_batchsize(self) -> None:
        cfg = self.cfg
        if self.gpu_memory_gb < 20:
            auto_batch_size = 2
        elif self.gpu_memory_gb < 45:
            auto_batch_size = 4
        elif self.gpu_memory_gb < 90:
            auto_batch_size = 32
        elif self.gpu_memory_gb < 120:
            auto_batch_size = 40
        else:
            auto_batch_size = 64

        if cfg_get(cfg, "per_device_batch_size", None) is None:
            cfg.per_device_batch_size = auto_batch_size
        global_bs = int(cfg_get(cfg, "global_batch_size", 256))
        self.grad_accumulation_steps = max(
            global_bs // (int(cfg.per_device_batch_size) * max(self.world_size, 1)), 1
        )
        logger.info(
            f"per_device_batch_size={cfg.per_device_batch_size} | grad_accumulation_steps={self.grad_accumulation_steps}"
        )

    def _setup_params(self) -> None:
        cfg = self.cfg
        self.log_dir = str(cfg_get(cfg, "log_dir", "./logs"))
        self.checkpoint_dir = _ensure_dir(
            str(cfg_get(cfg, "checkpoint_dir", os.path.join(self.log_dir, "checkpoint")))
        )
        self.optimizer_checkpoint_dir = _ensure_dir(
            str(
                cfg_get(
                    cfg,
                    "optimizer_checkpoint_dir",
                    os.path.join(self.log_dir, "optimizer_checkpoint"),
                )
            )
        )
        self.log_freq = int(cfg_get(cfg, "log_freq", 16))
        self.save_model_freq = int(cfg_get(cfg, "save_model_freq", 100))
        self.save_model_start = int(cfg_get(cfg, "save_model_start", 0))
        self.save_optimizer_freq = int(cfg_get(cfg, "save_optimizer_freq", 0))
        self.save_optimizer_on_final = bool(cfg_get(cfg, "save_optimizer_on_final", False))
        self.max_grad_norm = float(cfg_get(cfg, "max_grad_norm", 1.0))
        self.use_amp = bool(cfg_get(cfg, "use_amp", True)) and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if bool(cfg_get(cfg, "use_bf16", True)) else torch.float32
        self.empty_cache_freq = int(cfg_get(cfg, "empty_cache_freq", 0))

        self.dagger_min_buffer_size = int(cfg_get(cfg, "dagger_min_buffer_size", 4))
        self.dagger_sample_window_size = int(cfg_get(cfg, "dagger_sample_window_size", 200))
        self.dagger_online_mix_ratio = int(cfg_get(cfg, "dagger_online_mix_ratio", 1))
        self.dagger_offline_mix_ratio = int(cfg_get(cfg, "dagger_offline_mix_ratio", 0))
        self.dagger_offline_mix_root = str(
            cfg_get(
                cfg,
                "dagger_offline_mix_root",
                cfg_get(cfg_get(cfg_get(cfg, "data"), "finetune"), "stats_data_path", ""),
            )
            or ""
        ).strip()
        self.dagger_offline_rng = np.random.default_rng(int(cfg_get(cfg, "seed", 42)))
        if self.dagger_offline_mix_ratio > 0:
            if not self.dagger_offline_mix_root:
                raise ValueError(
                    "dagger_offline_mix_root must be set when dagger_offline_mix_ratio > 0"
                )
            self.dagger_offline_source_traj_dirs = self._discover_dataset_traj_dirs(
                self.dagger_offline_mix_root
            )
        else:
            self.dagger_offline_source_traj_dirs = []

        self.async_checkpoint_save = (
            bool(cfg_get(cfg, "async_checkpoint_save", True)) and self.mode_cfg.mode == "offline"
        )
        self.run_eval = (
            hasattr(cfg, "data")
            and hasattr(cfg.data, "finetune_val")
            and self.mode_cfg.eval_interval > 0
        )
        self.use_wandb = bool(cfg_get(cfg, "wandb", False)) and self.main_rank
        logger.info(
            f"Mode={self.mode_cfg.mode} | max_updates_total={self.mode_cfg.max_updates_total} | "
            f"max_epochs={self.mode_cfg.max_epochs} | updates_per_rollout={self.mode_cfg.updates_per_rollout}"
        )

    def _setup_resume(self) -> None:
        cfg = self.cfg
        resume_path = str(cfg_get(cfg, "resume_checkpoint_path", "") or "").strip()
        latest_optimizer = self._latest_checkpoint_path_in_dir(self.optimizer_checkpoint_dir)
        if (
            resume_path
            and latest_optimizer
            and _checkpoint_step(latest_optimizer) > _checkpoint_step(resume_path)
        ):
            with open_dict(cfg):
                cfg.resume_checkpoint_path = latest_optimizer
            logger.info(
                f"Override resume_checkpoint_path with newer optimizer checkpoint in current run dir: "
                f"{latest_optimizer} > {resume_path}"
            )
            resume_path = latest_optimizer
        elif not resume_path:
            latest = latest_optimizer or self._latest_checkpoint_path_in_dir(self.checkpoint_dir)
            if latest:
                with open_dict(cfg):
                    cfg.resume_checkpoint_path = latest
                resume_path = latest
                logger.info(f"Auto-resume from latest checkpoint: {resume_path}")

        self.current_checkpoint_path = resume_path or self._infer_model_source_from_cfg()

    def _log_config(self):
        config = OmegaConf.to_container(self.cfg, resolve=False)
        if isinstance(config.get("wandb"), dict):
            config["wandb"].pop("key", None)
        return config

    def _setup_wandb(self) -> None:
        if not self.use_wandb:
            return
        if wandb is None:
            raise ImportError("wandb is not installed but cfg.wandb is enabled")

        options = self.cfg.wandb
        if cfg_get(options, "key"):
            os.environ["WANDB_API_KEY"] = str(options.key)
        if cfg_get(options, "host"):
            os.environ["WANDB_BASE_URL"] = str(options.host)

        wandb.init(
            project=cfg_get(options, "project", "vla"),
            entity=cfg_get(options, "entity"),
            name=cfg_get(options, "run"),
            id=self.wandb_id,
            resume="allow" if self.wandb_id else None,
            config=self._log_config(),
        )
        self.wandb_id = wandb.run.id if wandb.run is not None else None

    @staticmethod
    def _latest_checkpoint_path_in_dir(checkpoint_dir: str | Path) -> str:
        checkpoint_dir = Path(checkpoint_dir)
        if not checkpoint_dir.exists():
            return ""
        best_num = -1
        best_path = ""
        for path in checkpoint_dir.glob("step*.pt"):
            match = re.fullmatch(r"step(\d+)\.pt", path.name)
            if match is None:
                continue
            step = int(match.group(1))
            if step > best_num:
                best_num = step
                best_path = str(path)
        return best_path

    def _latest_checkpoint_path(self) -> str:
        optimizer_path = self._latest_checkpoint_path_in_dir(self.optimizer_checkpoint_dir)
        if optimizer_path:
            return optimizer_path
        return self._latest_checkpoint_path_in_dir(self.checkpoint_dir)

    def _infer_model_source_from_cfg(self) -> str:
        for key in (
            "resume_checkpoint_path",
            "inference_checkpoint_path",
            "init_ckpt",
            "pretrained_model_path",
        ):
            value = str(cfg_get(self.cfg, key, "") or "").strip()
            if value:
                return value
        return ""

    def _discover_human_traj_dirs(self, rollout_dir: str | Path) -> list[str]:
        root = Path(rollout_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"rollout_dir not found: {root}")

        human_dirs: list[str] = []
        for traj_dir in directories(root):
            mask = load_ownership(traj_dir)
            if mask is not None:
                if mask.any():
                    human_dirs.append(str(traj_dir))
                continue
            meta_path = traj_dir / "meta.json"
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception as exc:
                logger.warning(f"Skip unreadable meta.json under {traj_dir}: {exc}")
                continue
            if bool(meta.get("human_collect", False)):
                human_dirs.append(str(traj_dir))
        return human_dirs

    def _discover_dataset_traj_dirs(self, root_dir: str | Path) -> list[str]:
        root = Path(root_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"dataset root not found: {root}")
        if is_trajectory_dir(root):
            return [str(root)]
        traj_dirs = []
        for child in sorted(root.iterdir()):
            if child.is_dir() and not child.is_symlink() and is_trajectory_dir(child):
                traj_dirs.append(str(child.resolve()))
        return traj_dirs

    def _append_online_replay_traj_dirs(self, traj_dirs: list[str]) -> int:
        existing = set(self.online_replay_traj_dirs)
        added = 0
        for traj_dir in traj_dirs:
            resolved = str(Path(traj_dir).expanduser().resolve())
            if resolved in existing:
                continue
            self.online_replay_traj_dirs.append(resolved)
            existing.add(resolved)
            added += 1
        return added

    def _sample_offline_replay_traj_dirs(self, num_online_added: int) -> list[str]:
        if (
            num_online_added <= 0
            or self.dagger_offline_mix_ratio <= 0
            or not self.dagger_offline_source_traj_dirs
        ):
            return []
        target = int(
            math.floor(
                num_online_added
                * float(self.dagger_offline_mix_ratio)
                / float(self.dagger_online_mix_ratio)
            )
        )
        if target <= 0:
            return []
        existing = set(self.online_replay_traj_dirs)
        candidates = [
            traj_dir
            for traj_dir in self.dagger_offline_source_traj_dirs
            if traj_dir not in existing
        ]
        if target >= len(candidates):
            return list(candidates)
        selected = self.dagger_offline_rng.choice(candidates, size=target, replace=False)
        return [str(path) for path in selected.tolist()]

    def _get_active_online_replay_traj_dirs(self) -> list[str]:
        if self.dagger_sample_window_size <= 0:
            return list(self.online_replay_traj_dirs)
        return list(self.online_replay_traj_dirs[-self.dagger_sample_window_size :])

    def _estimate_steps_per_epoch(self, num_samples: int) -> int:
        effective_batch_size = max(
            1,
            int(self.cfg.per_device_batch_size)
            * max(self.world_size, 1)
            * max(self.grad_accumulation_steps, 1),
        )
        return max(1, math.ceil(int(num_samples) / effective_batch_size))

    def _rebuild_train_dataloader(self) -> None:
        assert self.ds_train is not None
        self.train_dataset = sft_sample_view(self.ds_train, self.train_dataset)

        sample_weights = self.train_dataset.sample_weights()
        if sample_weights is not None:
            self.train_sampler = DistributedWeightedSampler(
                sample_weights,
                num_replicas=self.world_size if self.multi_gpu else 1,
                rank=self.global_rank if self.multi_gpu else 0,
                seed=int(cfg_get(self.cfg, "seed", 0)),
            )
            shuffle = False
            if self.main_rank:
                logger.info(
                    "Policy SFT weighted data mix enabled\n" + self.ds_train.data_mix_summary_str()
                )
        elif self.multi_gpu:
            self.train_sampler = DistributedSampler(
                self.train_dataset,
                num_replicas=self.world_size,
                rank=self.global_rank,
                shuffle=True,
                drop_last=False,
            )
            shuffle = False
        else:
            self.train_sampler = None
            shuffle = True

        self.train_dataloader = DataLoader(
            self.train_dataset,
            collate_fn=sft_collator(self.ds_train),
            batch_size=int(self.cfg.per_device_batch_size),
            pin_memory=bool(cfg_get(self.cfg, "pin_memory", True)),
            num_workers=int(cfg_get(self.cfg, "num_workers", 4)),
            prefetch_factor=2 if int(cfg_get(self.cfg, "num_workers", 4)) > 0 else None,
            persistent_workers=int(cfg_get(self.cfg, "num_workers", 4)) > 0,
            sampler=self.train_sampler,
            shuffle=shuffle,
            drop_last=False,
        )

    def _build_sft_dataset(self, cfg, *, train):
        return build_sft_dataset(cfg, policy_type=self.policy_type, train=train)

    def _setup_dataset(self) -> None:
        cfg = self.cfg
        logger.info("Loading training dataset...")
        self.ds_train = self._build_sft_dataset(cfg.data.finetune, train=True)
        logger.info(
            "Training normalization ranges\n" + self.ds_train.normalizer.normalization_summary_str()
        )
        self._rebuild_train_dataloader()
        logger.info(
            f"Policy SFT sample view | samples={len(self.train_dataset)} | "
            f"steps_per_epoch={self._estimate_steps_per_epoch(len(self.train_dataset))}"
        )
        if self.run_eval:
            self.ds_val = self._build_sft_dataset(cfg.data.finetune_val, train=False)
            self.val_dataset = sft_sample_view(self.ds_val)
            self.val_dataloader = DataLoader(
                self.val_dataset,
                collate_fn=sft_collator(self.ds_val),
                batch_size=int(cfg.per_device_batch_size),
                pin_memory=bool(cfg_get(cfg, "pin_memory", True)),
                num_workers=int(cfg_get(cfg, "val_num_workers", 0)),
                shuffle=False,
                drop_last=False,
            )
        self._dataset_initialized = True

    def _setup_model_optimizer(self) -> None:
        assert self.ds_train is not None
        self.adapter = build_policy_adapter(
            self.cfg,
            dataset_statistics=self.ds_train.normalizer.statistics,
            device=str(self.device),
        )
        checkpoint_path = str(cfg_get(self.cfg, "resume_checkpoint_path", "") or "").strip() or None
        model, checkpoint_payload = self.adapter.load_policy(checkpoint_path)
        model = self._configure_training_model(model)
        self._on_policy_loaded(checkpoint_payload)
        self.current_checkpoint_path = checkpoint_path or self.current_checkpoint_path
        model.to(self.device)

        if self.multi_gpu:
            import torch.distributed as dist
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(
                model,
                device_ids=[self.local_rank],
                # The action loss bypasses parts of the language decoder.
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
            )
            dist.barrier()
            self.base_model = model.module
        else:
            self.base_model = model
        self.model = model

        self.trainable_parameters = [p for p in self.base_model.parameters() if p.requires_grad]
        if not self.trainable_parameters:
            raise RuntimeError(f"No trainable parameters found for {self.policy_type} SFT")

        self.action_optimizer, self.action_lr_scheduler = self.adapter.configure_optimizer(
            self.base_model
        )

        if (
            checkpoint_payload is not None
            and checkpoint_payload.get("action_optimizer") is not None
        ):
            self.cnt_update = int(checkpoint_payload.get("cnt_update", 0))
            self.cnt_batch = int(checkpoint_payload.get("cnt_batch", 0))
            self.cnt_epoch = int(checkpoint_payload.get("cnt_epoch", 0))
            resume_wandb = bool(cfg_get(cfg_get(self.cfg, "wandb", {}), "resume", True))
            self.wandb_id = checkpoint_payload.get("wandb_id", None) if resume_wandb else None
            opt_state = checkpoint_payload.get("action_optimizer", None)
            self.action_optimizer.load_state_dict(opt_state)
            optimizer_to(self.action_optimizer, self.device)
            sched_state = checkpoint_payload.get("action_lr_scheduler", None)
            if sched_state is not None:
                self.action_lr_scheduler.load_state_dict(sched_state)
            logger.info(f"Resumed optimizer state from {checkpoint_path}")
        elif checkpoint_payload is not None:
            logger.info(f"Loaded model-only checkpoint from {checkpoint_path}")

        self._model_initialized = True
        if self.main_rank:
            try:
                OmegaConf.save(self._log_config(), os.path.join(self.log_dir, "config.yaml"))
            except Exception as exc:
                logger.warning(f"Failed to save config.yaml: {exc}")

    def _configure_training_model(self, model: torch.nn.Module) -> torch.nn.Module:
        # Native VLA constructors can freeze individual layers even in VLM training mode.
        if self.cfg.train_vlm and not self.cfg.freeze_vision_encoder:
            model.requires_grad_(True)
            if self.policy_type == "smolvla" and not self.cfg.smolvla.train_state_proj:
                model.model.state_proj.requires_grad_(False)
        return model

    def _on_policy_loaded(self, payload) -> None:
        pass

    def _checkpoint_model(self):
        return self.base_model

    def _ensure_initialized(self) -> None:
        if not self._dataset_initialized:
            self._setup_dataset()
        if not self._model_initialized:
            self._setup_model_optimizer()

    def _prepare_batch(self, batch: Dict[str, Any], include_action: bool) -> Dict[str, Any]:
        assert self.adapter is not None
        assert self.ds_train is not None
        return self.adapter.finetune_batch_to_model_batch(
            batch, normalizer=self.ds_train.normalizer, include_action=include_action
        )

    def _complete_optimizer_step(self) -> None:
        assert self.action_optimizer is not None
        assert self.action_lr_scheduler is not None
        torch.nn.utils.clip_grad_norm_(
            self.trainable_parameters, max_norm=self.max_grad_norm, error_if_nonfinite=True
        )
        self.action_optimizer.step()
        self.action_lr_scheduler.step()
        self.action_optimizer.zero_grad(set_to_none=True)
        self.cnt_update += 1

    def _post_optimizer_step(self) -> None:
        if self.main_rank:
            self._maybe_finalize_async_checkpoint_save()
        if (
            self.run_eval
            and self.mode_cfg.eval_interval > 0
            and self.cnt_update > 0
            and self.cnt_update % self.mode_cfg.eval_interval == 0
        ):
            metrics = self._run_evaluation()
            if self.use_wandb and metrics:
                wandb.log(metrics, step=self.cnt_update, commit=False)

        final_by_updates = (
            self.mode_cfg.max_epochs <= 0 and self.cnt_update >= self.mode_cfg.max_updates_total
        )
        if (
            self.cnt_update % self.save_model_freq == 0 and self.cnt_update >= self.save_model_start
        ) or final_by_updates:
            self.save_training(self.cnt_update, self.cnt_batch, is_final=final_by_updates)
        if (
            self.save_optimizer_freq > 0
            and self.cnt_update > 0
            and self.cnt_update % self.save_optimizer_freq == 0
        ) or (final_by_updates and self.save_optimizer_on_final):
            self.save_optimizer_checkpoint(
                self.cnt_update, self.cnt_batch, is_final=final_by_updates
            )

    def _maybe_log_progress(self, recent_losses: list[float], start_time: float) -> None:
        if not self.main_rank or (self.cnt_batch != 1 and self.cnt_batch % self.log_freq != 0):
            return
        assert self.action_optimizer is not None
        peak_vram = (
            torch.cuda.max_memory_reserved(self.gpu_id) / (1024**3)
            if self.device.type == "cuda"
            else 0.0
        )
        avg_loss = (
            float(np.mean(recent_losses[-self.log_freq :])) if recent_losses else float("nan")
        )
        logger.info(
            f"Batch {self.cnt_batch} Update {self.cnt_update} Epoch {self.cnt_epoch}: "
            f"t {time.time() - start_time:8.3f} | vram {peak_vram:6.3f} | "
            f"loss {avg_loss:8.6f} | lr {self.action_optimizer.param_groups[0]['lr']:.8f}"
        )
        if self.use_wandb:
            wandb.log(
                {
                    "train loss": avg_loss,
                    "gradient steps": int(self.cnt_update),
                    "epoch": int(self.cnt_epoch),
                    "robot action lr": float(self.action_optimizer.param_groups[0]["lr"]),
                },
                step=self.cnt_update,
                commit=True,
            )

    def _run_evaluation(self) -> Dict[str, float]:
        if not self.run_eval or self.val_dataloader is None or self.ds_val is None:
            return {}
        assert self.model is not None
        assert self.base_model is not None
        assert self.adapter is not None

        self.model.eval()
        losses = []
        l1_losses = []
        with torch.inference_mode():
            for idx, batch in enumerate(self.val_dataloader):
                if idx >= self.mode_cfg.eval_batches:
                    break
                processed = self.adapter.finetune_batch_to_model_batch(
                    batch, normalizer=self.ds_val.normalizer, include_action=True
                )
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                    loss, _ = self.base_model(processed)
                    pred, target = self.adapter.evaluation_pair(self.base_model, processed)
                losses.append(float(loss.detach().cpu().item()))
                if self.policy_type in {"pi0", "pi05"}:
                    l1 = valid_time_mean((pred - target).abs(), processed["action_mask"]).mean()
                else:
                    l1 = F.l1_loss(pred, target)
                l1_losses.append(float(l1.detach().cpu().item()))

        self.model.train()
        if not losses:
            return {}
        metrics = {"eval loss": float(np.mean(losses)), "eval l1": float(np.mean(l1_losses))}
        logger.info(f"Eval | loss={metrics['eval loss']:.6f} | l1={metrics['eval l1']:.6f}")
        return metrics

    def _maybe_finalize_async_checkpoint_save(self) -> None:
        thread = self._checkpoint_save_thread
        if thread is None or thread.is_alive():
            return
        savepath = self._checkpoint_save_path
        thread.join()
        self._checkpoint_save_thread = None
        self._checkpoint_save_path = ""
        if self._checkpoint_save_error is not None:
            exc = self._checkpoint_save_error
            self._checkpoint_save_error = None
            raise RuntimeError(f"Async checkpoint save failed for {savepath}: {exc}") from exc

    def _wait_for_async_checkpoint_save(self) -> None:
        thread = self._checkpoint_save_thread
        if thread is None:
            return
        savepath = self._checkpoint_save_path
        thread.join()
        self._checkpoint_save_thread = None
        self._checkpoint_save_path = ""
        if self._checkpoint_save_error is not None:
            exc = self._checkpoint_save_error
            self._checkpoint_save_error = None
            raise RuntimeError(f"Async checkpoint save failed for {savepath}: {exc}") from exc

    def _build_checkpoint_payload(
        self, *, cnt_update: int, cnt_batch: int, is_final: bool, include_optimizer: bool
    ) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("model is not initialized")
        state_dict = self._checkpoint_model().state_dict()
        return {
            "policy_config": self.adapter.checkpoint_config() if self.adapter is not None else None,
            "cnt_update": int(cnt_update),
            "cnt_batch": int(cnt_batch),
            "cnt_epoch": int(self.cnt_epoch),
            "model": _snapshot_to_cpu_tree(state_dict),
            "action_optimizer": (
                _snapshot_to_cpu_tree(self.action_optimizer.state_dict())
                if include_optimizer and self.action_optimizer is not None
                else None
            ),
            "action_lr_scheduler": (
                _snapshot_to_cpu_tree(self.action_lr_scheduler.state_dict())
                if include_optimizer and self.action_lr_scheduler is not None
                else None
            ),
            "wandb_id": self.wandb_id,
            "is_final": bool(is_final),
            "checkpoint_type": "optimizer" if include_optimizer else "model",
        }

    def _write_checkpoint_payload(
        self, payload: dict[str, Any], savepath: str, *, cnt_update: int, cnt_batch: int
    ) -> None:
        target = Path(savepath)
        temporary = target.with_suffix(".pt.tmp")
        try:
            torch.save(payload, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        logger.info(
            f"Saved checkpoint: {savepath} | update={cnt_update} | batch={cnt_batch} | "
            f"epoch={payload['cnt_epoch']} | checkpoint_type={payload['checkpoint_type']}"
        )

    def _start_async_checkpoint_save(
        self, payload: dict[str, Any], savepath: str, *, cnt_update: int, cnt_batch: int
    ) -> None:
        self._checkpoint_save_error = None
        self._checkpoint_save_path = savepath

        def _worker() -> None:
            try:
                self._write_checkpoint_payload(
                    payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
                )
            except Exception as exc:  # pragma: no cover - surfaced on next join/finalize
                self._checkpoint_save_error = exc

        self._checkpoint_save_thread = threading.Thread(
            target=_worker, name=f"sft-ckpt-save-{cnt_update}", daemon=False
        )
        self._checkpoint_save_thread.start()
        logger.info(
            f"Queued async checkpoint save: {savepath} | update={cnt_update} | batch={cnt_batch} | "
            f"epoch={payload['cnt_epoch']}"
        )

    def save_training(self, cnt_update: int, cnt_batch: int, is_final: bool = False) -> str:
        savepath = os.path.join(self.checkpoint_dir, f"step{cnt_update}.pt")
        use_async_save = self.async_checkpoint_save and not is_final

        if self.multi_gpu:
            import torch.distributed as dist

            if self.main_rank:
                self._wait_for_async_checkpoint_save()
                payload = self._build_checkpoint_payload(
                    cnt_update=cnt_update,
                    cnt_batch=cnt_batch,
                    is_final=is_final,
                    include_optimizer=False,
                )
                if use_async_save:
                    self._start_async_checkpoint_save(
                        payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
                    )
                else:
                    self._write_checkpoint_payload(
                        payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
                    )
            dist.barrier()
        else:
            self._wait_for_async_checkpoint_save()
            payload = self._build_checkpoint_payload(
                cnt_update=cnt_update,
                cnt_batch=cnt_batch,
                is_final=is_final,
                include_optimizer=False,
            )
            if use_async_save:
                self._start_async_checkpoint_save(
                    payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
                )
            else:
                self._write_checkpoint_payload(
                    payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
                )
        self.current_checkpoint_path = savepath
        return savepath if self.main_rank else ""

    def save_optimizer_checkpoint(
        self, cnt_update: int, cnt_batch: int, is_final: bool = False
    ) -> str:
        savepath = os.path.join(self.optimizer_checkpoint_dir, f"step{cnt_update}.pt")

        if self.multi_gpu:
            import torch.distributed as dist

            if self.main_rank:
                self._wait_for_async_checkpoint_save()
                payload = self._build_checkpoint_payload(
                    cnt_update=cnt_update,
                    cnt_batch=cnt_batch,
                    is_final=is_final,
                    include_optimizer=True,
                )
                self._write_checkpoint_payload(
                    payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
                )
            dist.barrier()
        else:
            self._wait_for_async_checkpoint_save()
            payload = self._build_checkpoint_payload(
                cnt_update=cnt_update,
                cnt_batch=cnt_batch,
                is_final=is_final,
                include_optimizer=True,
            )
            self._write_checkpoint_payload(
                payload, savepath, cnt_update=cnt_update, cnt_batch=cnt_batch
            )
        return savepath if self.main_rank else ""

    def _train_updates(self, num_updates: int) -> None:
        assert self.train_dataloader is not None
        assert self.model is not None
        assert self.base_model is not None
        assert self.action_optimizer is not None
        assert self.action_lr_scheduler is not None

        self.model.train()
        self.action_optimizer.zero_grad(set_to_none=True)
        target_update = min(self.cnt_update + int(num_updates), self.mode_cfg.max_updates_total)
        recent_losses: list[float] = []
        start_time = time.time()

        while self.cnt_update < target_update:
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(self.cnt_epoch)
            for batch in self.train_dataloader:
                processed = self._prepare_batch(batch, include_action=True)
                is_grad_step = (self.cnt_batch + 1) % self.grad_accumulation_steps == 0
                sync_ctx = (
                    self.model.no_sync() if (self.multi_gpu and not is_grad_step) else nullcontext()
                )
                with sync_ctx:
                    with torch.autocast(
                        device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        loss, _ = self.model(processed)
                    (loss / self.grad_accumulation_steps).backward()

                self.last_loss = float(loss.detach().cpu().item())
                if not math.isfinite(self.last_loss):
                    raise FloatingPointError("Non-finite SFT loss")
                recent_losses.append(self.last_loss)
                self.cnt_batch += 1

                if is_grad_step:
                    self._complete_optimizer_step()
                    self._post_optimizer_step()

                self._maybe_log_progress(recent_losses, start_time)

                if (
                    self.empty_cache_freq > 0
                    and self.cnt_batch % self.empty_cache_freq == 0
                    and self.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                if self.cnt_update >= target_update:
                    return
            self.cnt_epoch += 1

    def _train_epochs(self, num_epochs: int) -> None:
        assert self.train_dataloader is not None
        assert self.model is not None
        assert self.base_model is not None
        assert self.action_optimizer is not None
        assert self.action_lr_scheduler is not None

        self.model.train()
        self.action_optimizer.zero_grad(set_to_none=True)
        target_epoch = self.cnt_epoch + int(num_epochs)
        recent_losses: list[float] = []
        start_time = time.time()

        while self.cnt_epoch < target_epoch:
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(self.cnt_epoch)
            batches_in_pass = len(self.train_dataloader)
            for local_batch_idx, batch in enumerate(self.train_dataloader):
                group_start = (
                    local_batch_idx // self.grad_accumulation_steps
                ) * self.grad_accumulation_steps
                group_end = min(group_start + self.grad_accumulation_steps, batches_in_pass)
                group_size = max(1, group_end - group_start)
                is_grad_step = (local_batch_idx + 1) == group_end
                processed = self._prepare_batch(batch, include_action=True)
                sync_ctx = (
                    self.model.no_sync() if (self.multi_gpu and not is_grad_step) else nullcontext()
                )
                with sync_ctx:
                    with torch.autocast(
                        device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        loss, _ = self.model(processed)
                    (loss / group_size).backward()

                self.last_loss = float(loss.detach().cpu().item())
                if not math.isfinite(self.last_loss):
                    raise FloatingPointError("Non-finite SFT loss")
                recent_losses.append(self.last_loss)
                self.cnt_batch += 1

                if is_grad_step:
                    self._complete_optimizer_step()
                    self._post_optimizer_step()

                self._maybe_log_progress(recent_losses, start_time)

                if (
                    self.empty_cache_freq > 0
                    and self.cnt_batch % self.empty_cache_freq == 0
                    and self.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()

            self.cnt_epoch += 1

    def train_offline(self) -> None:
        self._ensure_initialized()
        if self.mode_cfg.max_epochs > 0:
            remaining_epochs = self.mode_cfg.max_epochs - self.cnt_epoch
            if remaining_epochs <= 0:
                logger.info("Already reached max_epochs, skip offline training.")
                return
            logger.info(f"Offline training: remaining_epochs={remaining_epochs}")
            self._train_epochs(remaining_epochs)
            self.save_training(self.cnt_update, self.cnt_batch, is_final=True)
            if self.save_optimizer_on_final:
                self.save_optimizer_checkpoint(self.cnt_update, self.cnt_batch, is_final=True)
            return

        remaining = self.mode_cfg.max_updates_total - self.cnt_update
        if remaining <= 0:
            logger.info("Already reached max_updates_total, skip offline training.")
            return
        logger.info(f"Offline training: remaining_updates={remaining}")
        self._train_updates(remaining)

    def train_on_rollout(
        self,
        rollout_dir: str,
        human_traj_dirs: Optional[list[str]] = None,
        *,
        model_traj_dirs: Optional[list[str]] = None,
        request_id: str = "",
    ) -> str:
        if human_traj_dirs is not None:
            new_human_traj_dirs = [
                str(Path(path).expanduser().resolve())
                for path in human_traj_dirs
                if str(path).strip()
            ]
        else:
            new_human_traj_dirs = self._discover_human_traj_dirs(rollout_dir)

        num_added = self._append_online_replay_traj_dirs(new_human_traj_dirs)
        num_offline_added = self._append_online_replay_traj_dirs(
            self._sample_offline_replay_traj_dirs(num_added)
        )
        total_replay_trajs = len(self.online_replay_traj_dirs)
        active_replay_trajs = self._get_active_online_replay_traj_dirs()

        if not self.online_replay_traj_dirs:
            if self.current_checkpoint_path:
                logger.info(
                    f"No human trajectories found under rollout={rollout_dir}; keep current checkpoint {self.current_checkpoint_path}"
                )
                return self.current_checkpoint_path
            raise RuntimeError(
                f"No human trajectories found under rollout={rollout_dir}, and no current checkpoint is available."
            )

        if total_replay_trajs < self.dagger_min_buffer_size:
            logger.info(
                f"DAgger replay not ready yet | replay_total={total_replay_trajs} | min_buffer_size={self.dagger_min_buffer_size}"
            )
            if self.current_checkpoint_path:
                return self.current_checkpoint_path
            raise RuntimeError(
                "DAgger replay buffer is not ready and no current checkpoint is available."
            )

        if not self._dataset_initialized:
            with open_dict(self.cfg):
                self.cfg.data.finetune.data_path = list(active_replay_trajs)
                self.cfg.data.finetune.enable_image_cache = True
                if int(getattr(self.cfg.data.finetune, "image_cache_max_trajs", 0)) <= 0:
                    self.cfg.data.finetune.image_cache_max_trajs = max(
                        self.dagger_sample_window_size, 1
                    )
            self._ensure_initialized()
        else:
            assert self.ds_train is not None
            self.ds_train.update_online_replay(active_replay_trajs)
            self._rebuild_train_dataloader()

        remaining_total = self.mode_cfg.max_updates_total - self.cnt_update
        if remaining_total <= 0:
            logger.info("Reached max_updates_total already, saving final checkpoint only.")
            return self.save_training(self.cnt_update, self.cnt_batch, is_final=True)

        n_updates = min(self.mode_cfg.updates_per_rollout, remaining_total)
        logger.info(
            "Online DAgger SFT "
            f"| rollout={rollout_dir} "
            f"| new_human_trajs={len(new_human_traj_dirs)} "
            f"| replay_added_online={num_added} "
            f"| replay_added_offline={num_offline_added} "
            f"| replay_total={total_replay_trajs} "
            f"| replay_active={len(active_replay_trajs)} "
            f"| updates={n_updates}"
        )
        self._train_updates(n_updates)
        return self.save_training(
            self.cnt_update,
            self.cnt_batch,
            is_final=(self.cnt_update >= self.mode_cfg.max_updates_total),
        )

    def close(self, *, destroy_process_group: bool = True) -> None:
        if self.main_rank:
            self._wait_for_async_checkpoint_save()
        if self.use_wandb and wandb is not None and wandb.run is not None:
            wandb.finish()
        if not self.multi_gpu:
            return
        if not destroy_process_group:
            return
        import torch.distributed as dist

        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
