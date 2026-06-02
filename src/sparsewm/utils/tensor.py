from __future__ import annotations

import math
from typing import Iterable

import torch


def assert_shape(x: torch.Tensor, pattern: Iterable[int | None], name: str = "tensor") -> None:
    expected = tuple(pattern)
    actual = tuple(x.shape)
    assert len(actual) == len(expected), f"{name}: expected rank {len(expected)}, got {actual}"
    for i, (a, e) in enumerate(zip(actual, expected)):
        if e is not None:
            assert a == e, f"{name}: dim {i} expected {e}, got {actual}"


def infer_grid_hw(num_patches: int) -> tuple[int, int]:
    side = int(math.sqrt(num_patches))
    assert side * side == num_patches, f"num_patches must be square, got {num_patches}"
    return side, side


def rank_normalize(scores: torch.Tensor) -> torch.Tensor:
    assert scores.dim() >= 1, f"rank_normalize expects at least 1D, got {scores.shape}"
    n = scores.shape[-1]
    if n <= 1:
        return torch.zeros_like(scores)
    order = torch.argsort(scores, dim=-1)
    ranks = torch.empty_like(order, dtype=scores.dtype)
    values = torch.linspace(0.0, 1.0, n, device=scores.device, dtype=scores.dtype)
    expand_values = values.expand_as(scores)
    ranks.scatter_(-1, order, expand_values)
    return ranks


def gather_patches(features: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    assert features.dim() == 3, f"features must be [B,N,D], got {features.shape}"
    assert indices.dim() == 2, f"indices must be [B,K], got {indices.shape}"
    b, n, d = features.shape
    assert indices.shape[0] == b, f"batch mismatch {indices.shape[0]} vs {b}"
    if indices.numel() > 0:
        assert int(indices.min()) >= 0 and int(indices.max()) < n, "selected index out of range"
    expanded = indices.long().unsqueeze(-1).expand(-1, -1, d)
    return torch.gather(features, dim=1, index=expanded)
