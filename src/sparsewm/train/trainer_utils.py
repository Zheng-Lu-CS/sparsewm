from __future__ import annotations

import torch


class EMANormalizer:
    def __init__(self, tau: float = 0.99, eps: float = 1e-6):
        self.tau = tau
        self.eps = eps
        self.value: float | None = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        scalar = float(x.detach().mean().cpu())
        self.value = scalar if self.value is None else self.tau * self.value + (1.0 - self.tau) * scalar
        return x / (self.value + self.eps)


def write_saliency(current_dense_tokens: torch.Tensor, decision_loss: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(decision_loss, current_dense_tokens, retain_graph=True, allow_unused=True)[0]
    if grad is None:
        return torch.zeros(current_dense_tokens.shape[:-1], device=current_dense_tokens.device, dtype=current_dense_tokens.dtype)
    return (current_dense_tokens * grad).abs().sum(dim=-1).detach()
