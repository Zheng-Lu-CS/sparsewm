from __future__ import annotations

import copy
import logging

import torch
import torch.nn as nn

from sparsewm.utils.tensor import assert_shape

LOG = logging.getLogger(__name__)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def make_norm(dim: int, kind: str = "rmsnorm") -> nn.Module:
    if kind.lower() == "rmsnorm":
        return RMSNorm(dim)
    if kind.lower() == "layernorm":
        return nn.LayerNorm(dim)
    raise ValueError(f"unknown norm {kind}")


class ResidualAdapter(nn.Module):
    def __init__(
        self,
        dino_dim: int,
        d_model: int = 512,
        hidden_dim: int = 1024,
        alpha_init: float = 0.1,
        norm: str = "rmsnorm",
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(dino_dim, d_model)
        self.norm = make_norm(d_model, norm)
        self.delta = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, d_model))
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        assert p.shape[-1] == self.dino_dim, f"adapter expected D_dino={self.dino_dim}, got {p.shape}"
        u = self.in_proj(p)
        z = u + self.alpha * self.delta(self.norm(u))
        assert_shape(z, (*p.shape[:-1], self.d_model), "adapted_features")
        LOG.debug("ResidualAdapter input=%s output=%s alpha=%.4f", tuple(p.shape), tuple(z.shape), float(self.alpha.detach()))
        return z


class TargetAdapterEMA(nn.Module):
    def __init__(self, online_adapter: ResidualAdapter, tau: float = 0.99):
        super().__init__()
        self.tau = float(tau)
        self.target_adapter = copy.deepcopy(online_adapter)
        self.target_adapter.requires_grad_(False)
        self.target_adapter.eval()

    @torch.no_grad()
    def update(self, online_adapter: ResidualAdapter) -> float:
        sq_delta = 0.0
        count = 0
        for target, online in zip(self.target_adapter.parameters(), online_adapter.parameters()):
            before = target.data.clone()
            target.data.mul_(self.tau).add_(online.data, alpha=1.0 - self.tau)
            sq_delta += (target.data - before).pow(2).sum().item()
            count += target.numel()
        return (sq_delta / max(1, count)) ** 0.5

    @torch.no_grad()
    def forward(self, dino_features: torch.Tensor) -> torch.Tensor:
        return self.target_adapter(dino_features).detach()
