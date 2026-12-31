# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


class MetricLogger:
    """Write local TensorBoard events and the resolved training configuration."""

    def __init__(self, cfg: DictConfig, *, initial_step: int = 0):
        from torch.utils.tensorboard import SummaryWriter

        if initial_step < 0:
            raise ValueError(f"initial_step must be >= 0, got {initial_step}")
        path = Path(cfg.runner.logger.get("log_path", "logs")) / "tensorboard"
        path.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, path / "config.yaml", resolve=True)
        self.writer = SummaryWriter(str(path), purge_step=initial_step or None)

    def log(self, data, step):
        for key, value in self._sanitize_metrics(data).items():
            self.writer.add_scalar(key, value, step)

    def finish(self):
        self.writer.close()

    @staticmethod
    def _sanitize_metrics(data: dict) -> dict:
        sanitized = {}
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    sanitized[key] = value.detach().cpu().item()
                else:
                    sanitized[key] = value.detach().float().mean().cpu().item()
            elif isinstance(value, np.ndarray):
                sanitized[key] = float(value.mean()) if value.size else 0.0
            elif isinstance(value, np.generic):
                sanitized[key] = value.item()
            else:
                sanitized[key] = value
        return sanitized
