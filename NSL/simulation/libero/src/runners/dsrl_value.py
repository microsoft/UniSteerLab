from __future__ import annotations

import torch


def _build_value_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int,
) -> torch.nn.Sequential:
    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")

    layers: list[torch.nn.Module] = []
    current_dim = input_dim
    for _ in range(num_layers):
        layers.append(torch.nn.Linear(current_dim, hidden_dim))
        layers.append(torch.nn.ReLU())
        current_dim = hidden_dim
    layers.append(torch.nn.Linear(current_dim, output_dim))
    return torch.nn.Sequential(*layers)


class DSRLScalarValueNet(torch.nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.net = _build_value_mlp(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=num_layers,
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states).squeeze(-1)

    def predict_value_from_output(self, output: torch.Tensor) -> torch.Tensor:
        return output.float()

    def predict_value(self, states: torch.Tensor) -> torch.Tensor:
        return self.predict_value_from_output(self.forward(states))

    def compute_loss_from_output(
        self,
        output: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return torch.nn.functional.mse_loss(output.float(), targets.float())

    def compute_loss(self, states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.compute_loss_from_output(self.forward(states), targets)


class DSRLDistributionalValueNet(torch.nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        v_min: float = 0.0,
        v_max: float = 1.0,
        n_bins: int = 16,
    ):
        super().__init__()
        if n_bins <= 1:
            raise ValueError(f"n_bins must be > 1, got {n_bins}")
        if v_max <= v_min:
            raise ValueError(f"v_max must be > v_min, got v_min={v_min}, v_max={v_max}")

        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_bins = int(n_bins)
        self.net = _build_value_mlp(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            output_dim=n_bins,
            num_layers=num_layers,
        )
        self.register_buffer(
            "bin_centers",
            torch.linspace(self.v_min, self.v_max, self.n_bins, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)

    def clamp_targets(self, targets: torch.Tensor) -> torch.Tensor:
        return targets.float().clamp(min=self.v_min, max=self.v_max)

    def target_to_bin_indices(self, targets: torch.Tensor) -> torch.Tensor:
        clamped = self.clamp_targets(targets)
        distances = torch.abs(clamped.unsqueeze(-1) - self.bin_centers.unsqueeze(0))
        return torch.argmin(distances, dim=-1)

    def predict_value_from_output(self, output: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(output.float(), dim=-1)
        return torch.sum(probs * self.bin_centers.unsqueeze(0), dim=-1)

    def predict_value(self, states: torch.Tensor) -> torch.Tensor:
        return self.predict_value_from_output(self.forward(states))

    def compute_loss_from_output(
        self,
        output: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        target_bins = self.target_to_bin_indices(targets)
        return torch.nn.functional.cross_entropy(output.float(), target_bins)

    def compute_loss(self, states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.compute_loss_from_output(self.forward(states), targets)


def _unwrap_value_model(value_model: torch.nn.Module) -> torch.nn.Module:
    return value_model.module if hasattr(value_model, "module") else value_model


def predict_values(value_model: torch.nn.Module, states: torch.Tensor) -> torch.Tensor:
    raw_output = value_model(states)
    model = _unwrap_value_model(value_model)
    if hasattr(model, "predict_value_from_output"):
        return model.predict_value_from_output(raw_output).float()
    if hasattr(model, "predict_value"):
        return model.predict_value(states).float()
    return raw_output.float()


def compute_value_loss(
    value_model: torch.nn.Module,
    states: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    raw_output = value_model(states)
    model = _unwrap_value_model(value_model)
    if hasattr(model, "compute_loss_from_output"):
        return model.compute_loss_from_output(raw_output, targets)
    if hasattr(model, "compute_loss"):
        return model.compute_loss(states, targets)
    return torch.nn.functional.mse_loss(raw_output.float(), targets.float())


__all__ = [
    "DSRLDistributionalValueNet",
    "DSRLScalarValueNet",
    "compute_value_loss",
    "predict_values",
]
