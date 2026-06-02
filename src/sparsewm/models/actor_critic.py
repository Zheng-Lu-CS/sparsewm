from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from sparsewm.losses.rl_losses import lambda_returns, unimix_logits
from sparsewm.models.heads import MLPHead


class ActorCriticSkeleton(nn.Module):
    def __init__(self, d_model: int = 512, num_actions: int = 18, hidden_dim: int = 512, gamma: float = 0.985, lambd: float = 0.95, entropy_coef: float = 3e-4):
        super().__init__()
        self.gamma = gamma
        self.lambd = lambd
        self.entropy_coef = entropy_coef
        self.policy = MLPHead(d_model, num_actions, small_last_std=0.01)
        self.value = MLPHead(d_model, 255, zero_last=True)

    def action_distribution(self, latent: torch.Tensor) -> Categorical:
        return Categorical(logits=unimix_logits(self.policy(latent), 0.01))

    def sample(self, latent: torch.Tensor) -> torch.Tensor:
        return self.action_distribution(latent).sample()

    def debug_loss(self, latent: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        dist = self.action_distribution(latent[:, :-1])
        policy_loss = -dist.log_prob(actions).mean()
        value_scalar = self.value(latent).mean(dim=-1)
        returns = lambda_returns(rewards, value_scalar[:, :-1].detach(), dones, self.gamma, self.lambd)
        value_loss = F.mse_loss(value_scalar[:, :-1], returns)
        entropy = dist.entropy().mean()
        return policy_loss + value_loss - self.entropy_coef * entropy
