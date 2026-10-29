from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from src.agent.inference_agent import InferenceAgent
from src.model.OpenPi.openpi_common import _cfg_get
from src.trainer.HilSerlTrainer import GaussianChunkActor


class HilSerlActorAgent:
    """Official-HIL-SERL action-space actor on top of the frozen OpenPI backbone."""

    def __init__(self, cfg: Any, backbone_agent: InferenceAgent):
        self.cfg = cfg
        self.backbone_agent = backbone_agent
        self.device = backbone_agent.device
        self.horizon_steps = int(backbone_agent.ds_train.action_future_size)
        self.action_dim = int(_cfg_get(cfg, "action_dim", 7))
        self.flat_action_dim = int(self.horizon_steps * self.action_dim)
        self.state_dim = int(backbone_agent.get_dsrl_state_dim())
        actor_hidden_dims = tuple(int(v) for v in _cfg_get(_cfg_get(cfg, "hil_serl", {}), "actor_hidden_dims", (256, 256)))
        self.actor = GaussianChunkActor(
            state_dim=self.state_dim,
            flat_action_dim=self.flat_action_dim,
            hidden_dims=actor_hidden_dims,
        ).to(self.device)
        self.actor.eval()
        self.ready = False
        self.checkpoint_path: str | None = None
        self.update_step = 0

        ckpt = (
            _cfg_get(cfg, "hil_serl_actor_checkpoint_path", None)
            or _cfg_get(_cfg_get(cfg, "hil_serl", {}), "resume_checkpoint_path", None)
        )
        if ckpt:
            self.load_checkpoint(str(ckpt))

    def _encode_state(
        self,
        *,
        image: torch.Tensor,
        image_wrist: torch.Tensor | None,
        proprio: torch.Tensor,
        task_description: list[str],
    ) -> torch.Tensor:
        dsrl_obs = self.backbone_agent.build_dsrl_observation(
            image=image,
            image_wrist=image_wrist,
            proprio=proprio,
            task_description=task_description,
        )
        state_np = np.asarray(dsrl_obs["state"], dtype=np.float32)
        if state_np.ndim == 2:
            state_np = state_np[None, ...]
        if state_np.ndim != 3:
            raise ValueError(f"Unexpected HIL-SERL state shape: {list(state_np.shape)}")
        if state_np.shape[-1] != 1:
            raise ValueError(f"Expected trailing singleton state axis, got {list(state_np.shape)}")
        flat_state = state_np[..., 0]
        return torch.from_numpy(flat_state).to(self.device, dtype=torch.float32)

    def _full_action_mask(self, batch_size: int) -> torch.Tensor:
        return torch.ones((batch_size, self.horizon_steps), device=self.device, dtype=torch.bool)

    def status(self) -> dict[str, Any]:
        return {
            "ready": bool(self.ready),
            "checkpoint_path": self.checkpoint_path,
            "update_step": int(self.update_step),
            "horizon_steps": int(self.horizon_steps),
            "action_dim": int(self.action_dim),
            "flat_action_dim": int(self.flat_action_dim),
            "state_dim": int(self.state_dim),
        }

    def load_checkpoint(self, path: str) -> None:
        ckpt_path = str(Path(path).expanduser().resolve())
        from src.utils.checkpoint import load_checkpoint_state

        payload = load_checkpoint_state(ckpt_path)
        if not isinstance(payload, dict) or "actor" not in payload:
            raise TypeError(f"Invalid HIL-SERL checkpoint payload in {ckpt_path}")
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.actor.to(self.device)
        self.actor.eval()
        self.ready = True
        self.checkpoint_path = ckpt_path
        self.update_step = int(payload.get("cnt_update", payload.get("update_step", 0)))
        logger.info(
            f"Loaded HIL-SERL actor checkpoint from {ckpt_path} "
            f"(update_step={self.update_step})"
        )

    def act(
        self,
        *,
        image: torch.Tensor,
        image_wrist: torch.Tensor | None,
        proprio: torch.Tensor,
        task_description: list[str],
        deterministic: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.ready:
            raise RuntimeError("HIL-SERL actor is not loaded; call /load_hil_serl_checkpoint first")

        state_features = self._encode_state(
            image=image,
            image_wrist=image_wrist,
            proprio=proprio,
            task_description=task_description,
        )
        batch_size = int(state_features.shape[0])
        action_mask = self._full_action_mask(batch_size)
        flat_action_mask = action_mask.to(dtype=torch.float32).repeat_interleave(self.action_dim, dim=-1)

        with torch.no_grad():
            if deterministic:
                flat_actions = self.actor.mode(state_features)
                log_prob = torch.zeros((batch_size,), device=self.device, dtype=torch.float32)
            else:
                flat_actions, log_prob = self.actor.sample_and_log_prob(
                    state_features,
                    flat_action_mask=flat_action_mask,
                )

        action_norm = flat_actions.view(batch_size, self.horizon_steps, self.action_dim)
        action_norm = action_norm * action_mask.unsqueeze(-1).to(dtype=action_norm.dtype)
        action_norm_np = action_norm.detach().cpu().numpy().astype(np.float32, copy=False)
        action_np = self.backbone_agent.ds_train.denormalize(action_norm_np, norm_key="action")
        return (
            np.asarray(action_np[0], dtype=np.float32),
            {
                "action_pred_norm": np.asarray(action_norm_np[0], dtype=np.float32),
                "log_prob": np.asarray(log_prob.detach().cpu().numpy(), dtype=np.float32),
                "state_features": np.asarray(state_features.detach().cpu().numpy(), dtype=np.float32),
                "deterministic": bool(deterministic),
                "checkpoint_path": self.checkpoint_path,
                "update_step": int(self.update_step),
            },
        )
