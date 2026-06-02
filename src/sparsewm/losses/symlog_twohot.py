from __future__ import annotations

import torch
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class SymLogTwoHot:
    def __init__(self, num_bins: int = 255, lower: float = -20.0, upper: float = 20.0):
        assert num_bins >= 2
        self.num_bins = int(num_bins)
        self.lower = float(lower)
        self.upper = float(upper)

    def bins(self, device, dtype=torch.float32) -> torch.Tensor:
        return torch.linspace(self.lower, self.upper, self.num_bins, device=device, dtype=dtype)

    def encode(self, target: torch.Tensor) -> torch.Tensor:
        y = symlog(target).clamp(self.lower, self.upper)
        bins = self.bins(y.device, y.dtype)
        scaled = (y - self.lower) / (self.upper - self.lower) * (self.num_bins - 1)
        low = torch.floor(scaled).long().clamp(0, self.num_bins - 1)
        high = (low + 1).clamp(0, self.num_bins - 1)
        high_w = (scaled - low.float()).clamp(0, 1)
        low_w = 1.0 - high_w
        out = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=target.dtype)
        out.scatter_add_(-1, low.unsqueeze(-1), low_w.unsqueeze(-1))
        out.scatter_add_(-1, high.unsqueeze(-1), high_w.unsqueeze(-1))
        return out

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = self.encode(target).to(logits.dtype)
        assert logits.shape == probs.shape, f"twohot logits shape {logits.shape} target probs {probs.shape}"
        return -(probs * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        bins = self.bins(logits.device, logits.dtype)
        y = (probs * bins).sum(dim=-1)
        return symexp(y)
