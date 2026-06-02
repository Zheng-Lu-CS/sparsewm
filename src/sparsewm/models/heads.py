from __future__ import annotations

import torch
import torch.nn as nn

from sparsewm.models.adapter import make_norm


class FeatureHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(make_norm(d_model), nn.Linear(d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPHead(nn.Module):
    def __init__(self, d_model: int, out_dim: int, zero_last: bool = False, small_last_std: float | None = None, bias: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(make_norm(d_model), nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, out_dim))
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        if zero_last:
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, bias)
        elif small_last_std is not None:
            nn.init.normal_(last.weight, std=small_last_std)
            nn.init.constant_(last.bias, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RewardHead(MLPHead):
    def __init__(self, d_model: int, output_dim: int):
        super().__init__(d_model, output_dim, zero_last=True)


class ValueHead(MLPHead):
    def __init__(self, d_model: int, output_dim: int):
        super().__init__(d_model, output_dim, zero_last=True)


class ContinuationHead(MLPHead):
    def __init__(self, d_model: int):
        super().__init__(d_model, 1, small_last_std=1e-3, bias=2.0)


class PolicyHead(MLPHead):
    def __init__(self, d_model: int, num_actions: int):
        super().__init__(d_model, num_actions, small_last_std=0.01)


def build_heads(d_model: int, num_actions: int, reward_output_dim: int, value_output_dim: int) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            "feature": FeatureHead(d_model),
            "reward": RewardHead(d_model, reward_output_dim),
            "continuation": ContinuationHead(d_model),
            "value": ValueHead(d_model, value_output_dim),
            "policy": PolicyHead(d_model, num_actions),
        }
    )
