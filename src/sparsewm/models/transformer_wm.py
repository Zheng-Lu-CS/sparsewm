from __future__ import annotations

import logging

import torch
import torch.nn as nn

from sparsewm.models.adapter import make_norm
from sparsewm.utils.tensor import assert_shape

LOG = logging.getLogger(__name__)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm: str = "rmsnorm",
    ):
        super().__init__()
        self.norm1 = make_norm(d_model, norm)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=attn_dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = make_norm(d_model, norm)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        attn, _ = self.attn(y, y, y, need_weights=False)
        x = x + self.drop1(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class MemoryConditionedTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm: str = "rmsnorm",
    ):
        super().__init__()
        self.d_model = d_model
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, mlp_ratio, dropout, attn_dropout, norm) for _ in range(depth)]
        )
        self.final_norm = make_norm(d_model, norm)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.dim() == 3 and tokens.shape[-1] == self.d_model, f"tokens must be [B,L,{self.d_model}], got {tokens.shape}"
        x = tokens
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        assert_shape(x, tokens.shape, "transformer_hidden")
        LOG.debug("MemoryConditionedTransformer tokens=%s hidden=%s", tuple(tokens.shape), tuple(x.shape))
        return x
