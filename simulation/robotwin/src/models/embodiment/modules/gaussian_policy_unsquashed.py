# Copyright 2026 The RLinf Authors.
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
#
import torch
import torch.nn as nn


_LOG_2PI = float(torch.log(torch.tensor(2.0 * torch.pi)).item())


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian over unbounded noise coordinates."""

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dims=(128, 128, 128),
        log_std_init=0.0,
        action_horizon=1,
        freeze_log_std: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.action_horizon = action_horizon
        self.freeze_log_std = bool(freeze_log_std)

        layers = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers.extend(
                [nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.ReLU()]
            )
            in_dim = out_dim

        self.shared_net = nn.Sequential(*layers)

        self.mean_layer = nn.Linear(in_dim, output_dim)
        if self.freeze_log_std:
            self.log_std_layer = None
            self.register_buffer(
                "fixed_log_std",
                torch.full((output_dim,), float(log_std_init), dtype=torch.float32),
            )
        else:
            self.log_std_layer = nn.Linear(in_dim, output_dim)

        self._init_weights(log_std_init)

    def _init_weights(self, log_std_init):
        # Make the initial policy exactly N(0, I) when log_std_init is zero.
        nn.init.zeros_(self.mean_layer.weight)
        nn.init.zeros_(self.mean_layer.bias)

        if self.freeze_log_std:
            return

        assert self.log_std_layer is not None
        nn.init.zeros_(self.log_std_layer.weight)
        nn.init.constant_(self.log_std_layer.bias, float(log_std_init))

    def forward(self, features, log_std_offset: float = 0.0):
        mean, log_std = self._compute_mean_log_std(
            features,
            log_std_offset=log_std_offset,
        )
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        return torch.distributions.Independent(normal, 1)

    def _compute_mean_log_std(self, features, log_std_offset: float = 0.0):
        h = self.shared_net(features)
        mean = self.mean_layer(h)
        if self.freeze_log_std:
            log_std = self.fixed_log_std.unsqueeze(0).expand(features.shape[0], -1)
        else:
            assert self.log_std_layer is not None
            log_std = self.log_std_layer(h)
        log_std = log_std + float(log_std_offset)
        log_std = torch.clamp(log_std, -20, 2)
        return mean, log_std

    def _log_prob_from_stats(self, mean, log_std, actions):
        if actions.dim() == 3:
            actions = actions[:, 0, :]

        std = torch.exp(log_std)
        normal_log_prob = -0.5 * (((actions - mean) / std) ** 2 + 2.0 * log_std + _LOG_2PI)
        normal_log_prob = torch.sum(normal_log_prob, dim=-1)
        return normal_log_prob / float(actions.shape[-1])

    def log_prob_from_mean_log_std(self, mean, log_std, actions):
        """Evaluate normalized action log-probability from explicit actor stats."""
        return self._log_prob_from_stats(mean, log_std, actions)

    def _entropy_from_log_std(self, log_std):
        return torch.sum(0.5 * (1.0 + _LOG_2PI) + log_std, dim=-1)

    def sample_from_mean_log_std(
        self,
        mean: torch.Tensor,
        log_std: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.exp(log_std)

        if deterministic:
            action = mean
            log_prob = torch.zeros(mean.shape[0], device=mean.device)
        else:
            normal = torch.distributions.Normal(mean, std)
            action = normal.rsample()

        action = action.unsqueeze(1).repeat(1, self.action_horizon, 1)

        if not deterministic:
            log_prob = self._log_prob_from_stats(mean, log_std, action)

        return action, log_prob

    def sample(
        self,
        features,
        deterministic=False,
        return_stats=False,
        log_std_offset: float = 0.0,
    ):
        """Sample generator-noise actions for inference."""
        mean, log_std = self._compute_mean_log_std(
            features,
            log_std_offset=log_std_offset,
        )
        action, log_prob = self.sample_from_mean_log_std(
            mean,
            log_std,
            deterministic=deterministic,
        )

        if return_stats:
            return action, log_prob, mean, log_std
        else:
             return action, log_prob

    def evaluate_actions(
        self,
        features,
        actions,
        average_entropy=False,
        log_std_offset: float = 0.0,
    ):
        """Evaluate log_prob and entropy for given actions.

        Args:
            features: [B, input_dim]
            actions: [B, action_horizon, output_dim] or [B, output_dim]

        Returns:
            log_prob: [B]
            entropy: [B]
        """
        if actions.dim() == 3:
            actions = actions[:, 0, :]

        mean, log_std = self._compute_mean_log_std(
            features,
            log_std_offset=log_std_offset,
        )
        log_prob = self._log_prob_from_stats(mean, log_std, actions)
        entropy = self._entropy_from_log_std(log_std)
        if average_entropy:
            entropy = entropy / float(actions.shape[-1])

        return log_prob, entropy
