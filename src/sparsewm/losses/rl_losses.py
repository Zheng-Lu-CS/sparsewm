from __future__ import annotations

import torch
import torch.nn.functional as F


def continuation_loss(logits: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
    target = (~dones.bool()).float()
    assert logits.squeeze(-1).shape == target.shape, f"continuation shape mismatch {logits.shape} vs {target.shape}"
    return F.binary_cross_entropy_with_logits(logits.squeeze(-1), target)


def lambda_returns(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, gamma: float = 0.985, lam: float = 0.95) -> torch.Tensor:
    assert rewards.shape == values.shape == dones.shape
    out = torch.zeros_like(rewards)
    next_return = values[:, -1]
    for t in reversed(range(rewards.shape[1])):
        cont = 1.0 - dones[:, t].float()
        next_return = rewards[:, t] + gamma * cont * ((1.0 - lam) * values[:, t] + lam * next_return)
        out[:, t] = next_return
    return out


def unimix_logits(logits: torch.Tensor, mix: float = 0.01) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    probs = (1.0 - mix) * probs + mix / logits.shape[-1]
    return torch.log(probs.clamp_min(1e-8))
