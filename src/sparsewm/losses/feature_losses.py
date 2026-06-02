from __future__ import annotations

import torch
import torch.nn.functional as F

from sparsewm.utils.tensor import infer_grid_hw


def cosine_feature_loss(pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    assert pred.shape == target.shape, f"feature loss shape mismatch {pred.shape} vs {target.shape}"
    loss = 1.0 - F.cosine_similarity(pred, target.detach(), dim=-1)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def local_correspondence_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    radius: int = 1,
    lambda_pos: float = 0.05,
) -> torch.Tensor:
    assert pred.shape == target.shape, f"corr loss shape mismatch {pred.shape} vs {target.shape}"
    b, n, _ = pred.shape
    h, w = infer_grid_hw(n)
    pred_n = F.normalize(pred, dim=-1)
    tgt_n = F.normalize(target.detach(), dim=-1)
    losses = []
    for idx in range(n):
        y, x = divmod(idx, w)
        candidates = []
        for yy in range(max(0, y - radius), min(h, y + radius + 1)):
            for xx in range(max(0, x - radius), min(w, x + radius + 1)):
                j = yy * w + xx
                dist = max(abs(y - yy), abs(x - xx))
                cos_loss = 1.0 - (pred_n[:, idx] * tgt_n[:, j]).sum(dim=-1)
                candidates.append(cos_loss + lambda_pos * dist)
        losses.append(torch.stack(candidates, dim=-1).min(dim=-1).values)
    return torch.stack(losses, dim=-1).mean()
