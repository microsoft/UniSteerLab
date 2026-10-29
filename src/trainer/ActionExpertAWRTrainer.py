"""Online success-label weighted flow matching on the SFT server's native Pi05 policy."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import msgpack
import numpy as np
import torch
from torch import nn
from torch.utils.data import default_collate
from loguru import logger
from omegaconf import open_dict
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

from src.dataset.dataset import FinetuneDataset
from src.tool.action_awr_rollout import adapter_identity, atomic_record, decision_key, record_path
from src.trainer.SFTTrainer import SFTTrainer
from src.trainer.AWRTrainer import (
    AWRConfig, CompletedEpisodeBuffer, SuccessFailureReplayBuffer, DistributionalValueNet,
    compute_awr_weights, binary_episode_returns, awr_update_counts,
)


class ActionFlowLoss(nn.Module):
    """Native loss for model chunks; native unreduced flow loss for padded human chunks."""
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, batch):
        mask = batch["action_mask"]
        if bool(mask.all()):
            return self.policy(batch, reduction="none")[0]
        images, image_masks = self.policy._preprocess_images(batch)
        actions = self.policy.prepare_action(batch)
        noise = self.policy.model.sample_noise(actions.shape, actions.device)
        times = self.policy.model.sample_time(len(actions), actions.device)
        losses = self.policy.model.forward(
            images, image_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
            actions, noise, times,
        )[:, :, :self.policy.config.output_features[ACTION].shape[0]]
        if mask.shape != losses.shape[:2] or not bool(mask.any(dim=1).all()):
            raise ValueError("Each action target needs a nonempty valid-time mask")
        return (losses.mean(dim=-1) * mask).sum(dim=1) / mask.sum(dim=1)


@dataclass
class ActionSample:
    path: str
    state: np.ndarray
    reward: float
    returns: float
    source: str

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state_dict(cls, data):
        if not Path(data["path"]).is_file():
            raise FileNotFoundError(f"Missing action replay record: {data['path']}")
        return cls(**data)


class ActionEpisodeBuffer(CompletedEpisodeBuffer):
    transition_type = ActionSample


class ActionReplay(SuccessFailureReplayBuffer):
    def __init__(self, cfg, seed):
        super().__init__(success_capacity=cfg.success_replay_capacity,
                         failure_capacity=cfg.failure_replay_capacity,
                         success_sample_ratio=cfg.success_sample_ratio, seed=seed)
        self.success_buffer = ActionEpisodeBuffer(cfg.success_replay_capacity)
        self.failure_buffer = ActionEpisodeBuffer(cfg.failure_replay_capacity)


class ActionExpertAWRTrainer(SFTTrainer):
    def __init__(self, cfg):
        if cfg.get("mode", "online") != "online" or cfg.get("openpi_policy_type") != "pi05":
            raise ValueError("Action AWR currently requires online Pi05")
        if bool(cfg.get("train_vlm", True)) or bool(cfg.get("lora", False)):
            raise ValueError("Action AWR requires train_vlm=false and lora=false")
        if int(cfg.horizon_steps) != 50 or int(cfg.inference_chunk_size) != 50 or int(cfg.control_replan_interval) != 10:
            raise ValueError("Action AWR uses 50-step targets and a 10-step control window")
        if cfg.data.finetune.get("use_img_aug", False) or not cfg.data.finetune.get("stats_data_path"):
            raise ValueError("Action AWR requires fixed stats_data_path and use_img_aug=false")
        if int(cfg.data.finetune.get("min_valid_action", 1)) != 1:
            raise ValueError("Action AWR needs min_valid_action=1 to preserve human terminal chunks")
        if int(cfg.data.finetune.get("decision_stride", 10)) != 10:
            raise ValueError("Human action AWR decision_stride must match control_replan_interval=10")
        if not bool(cfg.get("use_wrist", False)) or int(cfg.data.finetune.state_hist_size) != 1:
            raise ValueError("Action AWR uses primary+wrist images and a single current proprio state")
        if int(cfg.per_device_batch_size) < 1:
            raise ValueError("per_device_batch_size must be positive")
        if cfg.get("multi_gpu", False) and not cfg.get("auto_resume", True):
            raise ValueError("Per-round workers require auto_resume=true to retain Action AWR state")
        self.awr_cfg = AWRConfig.from_cfg(cfg)
        if self.awr_cfg.awr_loss_mode != "success_label_active_mean" or self.awr_cfg.entropy_coef != 0:
            raise ValueError("Action AWR implements success_label_active_mean without a Gaussian entropy term")
        if int(cfg.global_batch_size) != self.awr_cfg.batch_size:
            raise ValueError("global_batch_size must equal awr.batch_size")
        seed = int(cfg.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.processed_requests = {}
        self.processed_episodes = set()
        self.round_index = 0
        self._failed_round = False
        self.last_metrics = {}
        self._action_checkpoint = None
        super().__init__(cfg)
        if self.awr_cfg.batch_size % self.world_size:
            raise ValueError("awr.batch_size must be divisible by world_size")
        self.state_dim = int(cfg.get("proprio_dim", 7)) + int(
            self.policy.model.paligemma_with_expert.paligemma.config.text_config.hidden_size
        )
        self.io_identity = adapter_identity(self.adapter)
        self.replay_buffer = ActionReplay(self.awr_cfg, seed)
        self.value_net = DistributionalValueNet(
            state_dim=self.state_dim, hidden_dim=self.awr_cfg.value_hidden_dim,
            num_layers=self.awr_cfg.value_num_layers, v_min=self.awr_cfg.value_v_min,
            v_max=self.awr_cfg.value_v_max, n_bins=self.awr_cfg.value_n_bins,
        ).to(self.device)
        self.value_model = self.value_net
        if self.multi_gpu:
            self.value_model = torch.nn.parallel.DistributedDataParallel(
                self.value_net, device_ids=[self.local_rank],
            )
        self.value_opt = torch.optim.AdamW(
            self.value_net.parameters(), lr=self.awr_cfg.value_lr,
            betas=(self.awr_cfg.adam_beta1, self.awr_cfg.adam_beta2),
            eps=self.awr_cfg.adam_eps, weight_decay=self.awr_cfg.weight_decay,
        )
        self._restore_action_state()
        self._action_checkpoint = None
        logger.info(
            f"[action_awr] batch={self.awr_cfg.batch_size} actor_lr={self.awr_cfg.actor_lr} "
            f"value_lr={self.awr_cfg.value_lr} actor_ratio={self.awr_cfg.actor_update_ratio} "
            f"additional_value_ratio={self.awr_cfg.additional_value_update_ratio}; "
            "updates are computed from newly ingested chunks, without the SFT update cap"
        )

    def _setup_resume(self):
        if self.cfg.get("auto_resume", True):
            paths = sorted(Path(self.checkpoint_dir).glob("round_????????.pt"))
            if paths:
                with open_dict(self.cfg):
                    self.cfg.resume_checkpoint_path = str(paths[-1])
        self.current_checkpoint_path = self._infer_model_source_from_cfg()

    def _setup_dataset(self):
        # Reuse the SFT dataset for frozen statistics and human action/camera conversion.
        self.ds_train = FinetuneDataset(self.cfg.data.finetune, train=True)
        self._dataset_initialized = True

    def _configure_training_model(self, policy):
        policy.requires_grad_(False)
        policy.config.train_expert_only = True
        policy.model.config.train_expert_only = True
        policy.model.paligemma_with_expert.train_expert_only = True
        expert = policy.model.paligemma_with_expert.gemma_expert
        for module in (expert, policy.model.action_in_proj, policy.model.action_out_proj,
                       policy.model.time_mlp_in, policy.model.time_mlp_out):
            module.requires_grad_(True)
        for name, parameter in expert.named_parameters():
            if "lm_head" in name:
                parameter.requires_grad_(False)
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        self.policy = policy
        return ActionFlowLoss(policy)

    def _on_policy_loaded(self, payload):
        if payload and payload.get("algorithm") == "action_expert_awr":
            self._action_checkpoint = payload
        elif payload is not None:
            # A SFT checkpoint initializes weights, never the new RL optimizer/counters.
            payload.pop("action_optimizer", None)
            payload.pop("action_lr_scheduler", None)

    def _checkpoint_model(self):
        return self.policy

    def _setup_model_optimizer(self):
        super()._setup_model_optimizer()
        # AWR uses a constant LR, not the SFT warm-up/cosine schedule.
        for group in self.action_optimizer.param_groups:
            group.update(lr=self.awr_cfg.actor_lr,
                         betas=(self.awr_cfg.adam_beta1, self.awr_cfg.adam_beta2),
                         eps=self.awr_cfg.adam_eps, weight_decay=self.awr_cfg.weight_decay)

    def _read_record(self, path):
        with np.load(path, allow_pickle=False) as payload:
            result = {key: payload[key] for key in payload.files}
        if str(result["io_identity"]) != self.io_identity:
            raise ValueError(f"Action AWR normalization/model I/O mismatch: {path}")
        if result["action_target_norm"].shape != (50, int(self.cfg.action_dim)):
            raise ValueError(f"Action AWR requires a complete 50-step target: {path}")
        if result["state"].shape != (self.state_dim,):
            raise ValueError(f"Invalid value state: {path}")
        if result["action_mask"].shape != (50,) or not result["action_mask"].any():
            raise ValueError(f"Invalid target mask: {path}")
        if result["action_mask"].dtype != np.bool_ or result["proprio"].shape != (int(self.cfg.proprio_dim),):
            raise ValueError(f"Invalid target mask dtype/proprio shape: {path}")
        for key in ("image", "image_wrist"):
            if result[key].ndim != 3 or result[key].shape[0] != 3 or result[key].dtype != np.uint8:
                raise ValueError(f"Expected uint8 CHW {key}: {path}")
        for key in ("action_target_norm", "state", "proprio"):
            if not np.isfinite(result[key]).all():
                raise ValueError(f"Non-finite {key}: {path}")
        return result

    def _model_records(self, directory):
        episode = msgpack.unpackb((directory / "dsrl_episode.msgpack").read_bytes(), raw=False)
        steps = episode["steps"]
        if not steps:
            raise ValueError(f"Empty action AWR episode: {directory}")
        paths, previous = [], -1
        for step in steps:
            if int(step["step_index"]) <= previous:
                raise ValueError("Model decision indices must strictly increase")
            previous = int(step["step_index"])
            path = record_path(directory, step["action_awr_record"])
            record = self._read_record(path)
            if not record["action_mask"].all() or record["source_noise"].shape != (50, self.adapter.dsrl_internal_noise_dim()):
                raise ValueError(f"Model record must contain a full native chunk and source noise: {path}")
            if not np.isfinite(record["source_noise"]).all():
                raise ValueError(f"Non-finite source noise: {path}")
            if decision_key(record["state"], record["source_noise"]) != decision_key(step["state"], step["noise_action"]):
                raise ValueError(f"Action target/decision association mismatch: {path}")
            paths.append(path)
        return paths

    def _human_records(self, directory):
        metadata = self.ds_train._build_traj_metadata(directory)
        paths = []
        self.policy.eval()
        folder = Path(self.checkpoint_dir).parent / "human_action_replay" / hashlib.sha256(str(directory).encode()).hexdigest()
        for index in range(metadata["num_samples"]):
            sample = self.ds_train._get_data(metadata, index)
            path = folder / f"{int(sample['step_index']):08d}.npz"
            if self.main_rank:
                processed = self._prepare_batch(default_collate([sample]), include_action=True)
                raw_proprio = self.ds_train.denormalize(torch.as_tensor(sample["proprio"]), norm_key="proprio").reshape(1, -1)
                with torch.no_grad():
                    state = self.adapter.extract_dsrl_state(self.policy, model_batch=processed, raw_proprio=raw_proprio)
                atomic_record(path,
                    image=np.asarray(sample["image_primary"][0]).transpose(2, 0, 1),
                    image_wrist=np.asarray(sample["image_wrist"][0]).transpose(2, 0, 1),
                    proprio=raw_proprio.numpy().reshape(-1), instruction=np.asarray(sample["instruction"]),
                    state=state[0].float().cpu().numpy(), action_target_norm=processed[ACTION][0].float().cpu().numpy(),
                    action_mask=np.asarray(sample["action_mask"], dtype=bool), io_identity=np.asarray(self.io_identity),
                )
            paths.append(path)
        self._barrier()
        return paths

    def _barrier(self):
        if self.multi_gpu:
            torch.distributed.barrier()

    def _sample(self):
        # All ranks share the replay RNG; shard one global balanced sample for DDP.
        batch, mask = self.replay_buffer.sample(self.awr_cfg.batch_size)
        count = int(mask.sum())
        begin = self.global_rank * (len(batch) // self.world_size)
        end = begin + len(batch) // self.world_size
        return batch[begin:end], torch.as_tensor(mask[begin:end], device=self.device), count

    def _value_loss(self, samples):
        states = torch.as_tensor(np.stack([item.state for item in samples]), device=self.device)
        returns = torch.tensor([item.returns for item in samples], device=self.device)
        logits = self.value_model(states)
        values = self.value_net.predict_from_logits(logits)
        return self.value_net.compute_loss_from_logits(logits, returns), returns - values.detach(), values

    def _policy_batch(self, samples):
        records = [self._read_record(item.path) for item in samples]
        batch = self.adapter.observation_to_model_batch(
            image=torch.from_numpy(np.stack([item["image"] for item in records])),
            image_wrist=torch.from_numpy(np.stack([item["image_wrist"] for item in records])),
            proprio=torch.from_numpy(np.stack([item["proprio"] for item in records])),
            task_description=[str(item["instruction"]) for item in records],
        )
        # Already normalized with the collection policy's fixed processors. Never normalize twice.
        batch[ACTION] = torch.as_tensor(np.stack([item["action_target_norm"] for item in records]), device=self.device)
        batch["action_mask"] = torch.as_tensor(np.stack([item["action_mask"] for item in records]), device=self.device)
        return batch

    def _step_value(self, loss):
        self.value_opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.value_net.parameters(), self.awr_cfg.grad_clip_norm)
        self.value_opt.step()
        return float(norm)

    def update(self, actor_updates, additional_value_updates):
        self.model.train()
        totals = dict(actor_loss=0., value_loss=0., actor_grad_norm=0., value_grad_norm=0.,
                      success_weight_mean=0., failure_weight_mean=0., success_value_mean=0., failure_value_mean=0.)
        for _ in range(additional_value_updates):
            samples, _, _ = self._sample()
            self._step_value(self._value_loss(samples)[0])
        for _ in range(actor_updates):
            samples, success, global_success_count = self._sample()
            value_loss, advantages, values = self._value_loss(samples)
            weights = compute_awr_weights(advantages, beta=self.awr_cfg.beta,
                weight_clip_min=self.awr_cfg.weight_clip_min, weight_clip_max=self.awr_cfg.weight_clip_max,
                max_weight=self.awr_cfg.max_weight)
            self.action_optimizer.zero_grad(set_to_none=True)
            actor_loss_sum = 0.0
            micro = int(self.cfg.per_device_batch_size)
            for start in range(0, len(samples), micro):
                end = min(start + micro, len(samples))
                indices = [i for i in range(start, end) if bool(success[i])]
                # Every rank performs the final DDP backward, even if locally all samples failed.
                active = bool(indices)
                if not active:
                    indices = [start]
                batch = self._policy_batch([samples[i] for i in indices])
                sync = self.model.no_sync() if self.multi_gpu and end < len(samples) else nullcontext()
                with sync:
                    with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                        losses = self.model(batch)
                    loss = (losses.float() * weights[indices].detach()).sum() * float(active)
                    loss = loss * self.world_size / global_success_count
                    loss.backward()
                actor_loss_sum += float(loss.detach())
            norm = nn.utils.clip_grad_norm_(self.trainable_parameters, self.awr_cfg.grad_clip_norm)
            self.action_optimizer.step()
            totals["actor_loss"] += actor_loss_sum
            totals["actor_grad_norm"] += float(norm)
            totals["value_loss"] += float(value_loss.detach())
            totals["value_grad_norm"] += self._step_value(value_loss)
            for label, mask in (("success", success), ("failure", ~success)):
                # Sum with global denominators, then average over DDP ranks below.
                count = global_success_count if label == "success" else self.awr_cfg.batch_size - global_success_count
                totals[f"{label}_weight_mean"] += float(weights[mask].sum()) * self.world_size / count
                totals[f"{label}_value_mean"] += float(values[mask].detach().sum()) * self.world_size / count
            self.cnt_update += 1
            self.cnt_batch += 1
        for name in totals:
            value = torch.tensor(totals[name] / actor_updates, device=self.device)
            if self.multi_gpu:
                torch.distributed.all_reduce(value)
                value /= self.world_size
            totals[name] = float(value)
        return dict(totals, actor_updates=actor_updates,
                    value_updates=actor_updates + additional_value_updates,
                    additional_value_updates=additional_value_updates, update_step=self.cnt_update)

    def train_on_rollout(self, rollout_dir, human_traj_dirs=None, *, model_traj_dirs=None, request_id=""):
        if self._failed_round:
            raise RuntimeError("Previous Action AWR round failed; restart from the last complete checkpoint")
        if not request_id:
            raise ValueError("Action AWR requires request_id")
        groups = [(Path(path).resolve(), source) for source, paths in
                  (("model", model_traj_dirs or []), ("human", human_traj_dirs or [])) for path in paths]
        groups.sort(key=lambda item: str(item[0]))
        if not groups or len({path for path, _ in groups}) != len(groups):
            raise ValueError("Action AWR requires distinct model/human episode directories")
        request_signature = [(str(path), source) for path, source in groups]
        if request_id in self.processed_requests:
            if self.processed_requests[request_id] != request_signature:
                raise ValueError("Reused request_id has different trajectories")
            return self.current_checkpoint_path
        episodes = []
        for directory, source in groups:
            meta = json.loads((directory / "meta.json").read_text())
            success = bool(meta["success"]) and not bool(meta.get("is_reset", False))
            if source == "human" and not success:
                raise ValueError("Action AWR human supervision requires a successful, non-reset segment")
            paths = self._model_records(directory) if source == "model" else self._human_records(directory)
            identity = hashlib.sha256(json.dumps((source, str(directory))).encode()).hexdigest()
            if identity in self.processed_episodes:
                raise ValueError(f"Episode already ingested: {directory}")
            rewards, returns = binary_episode_returns(len(paths), success=success, gamma=self.awr_cfg.gamma)
            samples = [ActionSample(str(path), self._read_record(path)["state"], reward, target, source)
                       for path, reward, target in zip(paths, rewards, returns)]
            capacity = self.awr_cfg.success_replay_capacity if success else self.awr_cfg.failure_replay_capacity
            if len(samples) > capacity:
                raise ValueError(f"Episode exceeds replay capacity: {directory}")
            episodes.append((identity, success, samples))
        self._failed_round = True
        for identity, success, samples in episodes:
            buffer = self.replay_buffer.success_buffer if success else self.replay_buffer.failure_buffer
            buffer.add_episode(samples)
            self.processed_episodes.add(identity)
        count = sum(len(samples) for _, _, samples in episodes)
        started = time.monotonic()
        metrics = {}
        if self.replay_buffer.ready():
            updates = awr_update_counts(count, batch_size=self.awr_cfg.batch_size,
                actor_ratio=self.awr_cfg.actor_update_ratio,
                additional_value_ratio=self.awr_cfg.additional_value_update_ratio)
            metrics = self.update(*updates)
        self.last_metrics = dict(metrics, num_new_chunks=count, ready=self.replay_buffer.ready(),
            success_replay_size=len(self.replay_buffer.success_buffer),
            failure_replay_size=len(self.replay_buffer.failure_buffer),
            wall_elapsed_sec=time.monotonic() - started)
        self.processed_requests[request_id] = request_signature
        self.round_index += 1
        checkpoint = self._save_action_checkpoint()
        self._failed_round = False
        if self.main_rank:
            path = Path(self.log_dir) / f"round_{self.round_index:08d}_metrics.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(request_id=request_id, **self.last_metrics), indent=2))
            temporary.replace(path)
            logger.info(f"[action_awr] round={request_id} {self.last_metrics}")
        return checkpoint

    def _rng_state(self):
        return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state().tolist(),
                    cuda=torch.cuda.get_rng_state(self.device).tolist() if self.device.type == "cuda" else None)

    def _save_action_checkpoint(self):
        rngs = [self._rng_state()]
        if self.multi_gpu:
            rngs = [None] * self.world_size
            torch.distributed.all_gather_object(rngs, self._rng_state())
        path = Path(self.checkpoint_dir) / f"round_{self.round_index:08d}.pt"
        if self.main_rank:
            payload = self._build_checkpoint_payload(cnt_update=self.cnt_update, cnt_batch=self.cnt_batch,
                                                     is_final=False, include_optimizer=True)
            payload.update(algorithm="action_expert_awr", action_awr=dict(
                config=asdict(self.awr_cfg), io_identity=self.io_identity, world_size=self.world_size,
                value=self.value_net.state_dict(), value_optimizer=self.value_opt.state_dict(),
                replay=self.replay_buffer.state_dict(), rngs=rngs, round_index=self.round_index,
                processed_requests=self.processed_requests, processed_episodes=self.processed_episodes,
                last_metrics=self.last_metrics,
            ))
            temporary = path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(path)
        self._barrier()
        self.current_checkpoint_path = str(path)
        return str(path)

    def _restore_action_state(self):
        if self._action_checkpoint is None:
            # Model/value initialization is shared; runtime randomness differs across ranks.
            seed = int(self.cfg.get("seed", 42)) + 1_000_003 + self.global_rank
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return
        state = self._action_checkpoint["action_awr"]
        if state["config"] != asdict(self.awr_cfg) or state["io_identity"] != self.io_identity:
            raise ValueError("Action AWR checkpoint config/normalization mismatch")
        if state["world_size"] != self.world_size:
            raise ValueError("Action AWR resume requires the same world size")
        self.value_net.load_state_dict(state["value"])
        self.value_opt.load_state_dict(state["value_optimizer"])
        from src.utils.optim import optimizer_to
        optimizer_to(self.value_opt, self.device)
        self.replay_buffer.load_state_dict(state["replay"])
        self.processed_requests = state["processed_requests"]
        self.processed_episodes = state["processed_episodes"]
        self.round_index = state["round_index"]
        self.last_metrics = state["last_metrics"]
        rng = state["rngs"][self.global_rank]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(torch.tensor(rng["torch"], dtype=torch.uint8))
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state(torch.tensor(rng["cuda"], dtype=torch.uint8), self.device)
