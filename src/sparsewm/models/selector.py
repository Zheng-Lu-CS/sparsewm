from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparsewm.utils.tensor import infer_grid_hw, rank_normalize

LOG = logging.getLogger(__name__)

TYPE_IDS = {
    "current_dense": 0,
    "history_global": 1,
    "structural": 2,
    "uncertainty": 3,
    "value": 4,
    "policy": 5,
    "random": 6,
}


@dataclass
class SelectorOutput:
    selected_indices: torch.Tensor
    selected_types: torch.Tensor
    selected_scores: torch.Tensor
    stats: dict[str, float]


DEFAULT_QUOTAS = {
    "stage1": {"structural": 20, "uncertainty": 0, "value": 0, "policy": 0, "random": 4},
    "stage2": {"structural": 14, "uncertainty": 8, "value": 0, "policy": 0, "random": 2},
    "stage3": {"structural": 10, "uncertainty": 6, "value": 6, "policy": 0, "random": 2},
    "stage4": {"structural": 10, "uncertainty": 6, "value": 4, "policy": 2, "random": 2},
}


class QuotaSelector(nn.Module):
    def __init__(
        self,
        sparse_k: int = 24,
        score_ema_tau: float = 0.95,
        diversity_radius: int = 1,
        local_matching_radius: int = 1,
        quotas: dict | None = None,
        stage1_until: float = 0.20,
        stage2_until: float = 0.40,
        stage3_until: float = 0.70,
        enabled: dict | None = None,
        fast_topk: bool = True,
    ):
        super().__init__()
        self.sparse_k = int(sparse_k)
        self.score_ema_tau = float(score_ema_tau)
        self.diversity_radius = int(diversity_radius)
        self.local_matching_radius = int(local_matching_radius)
        self.quotas = quotas or DEFAULT_QUOTAS
        self.stage1_until = stage1_until
        self.stage2_until = stage2_until
        self.stage3_until = stage3_until
        self.enabled = enabled or {"structural": True, "uncertainty": True, "value": True, "policy": True, "random": True}
        self.fast_topk = bool(fast_topk)

    def quota_for_progress(self, progress: float) -> dict[str, int]:
        if progress < self.stage1_until:
            stage = "stage1"
        elif progress < self.stage2_until:
            stage = "stage2"
        elif progress < self.stage3_until:
            stage = "stage3"
        else:
            stage = "stage4"
        quotas = {k: int(v) for k, v in self.quotas[stage].items()}
        for name, is_enabled in self.enabled.items():
            if not is_enabled and name in quotas:
                quotas[name] = 0
        total = sum(quotas.values())
        if total < self.sparse_k:
            quotas["random"] = quotas.get("random", 0) + (self.sparse_k - total)
        elif total > self.sparse_k:
            overflow = total - self.sparse_k
            for name in ("policy", "value", "uncertainty", "structural", "random"):
                take = min(overflow, quotas.get(name, 0))
                quotas[name] = quotas.get(name, 0) - take
                overflow -= take
                if overflow == 0:
                    break
        return quotas

    def _local_neighbors(self, index: int, hw: tuple[int, int], radius: int) -> list[int]:
        h, w = hw
        y, x = divmod(index, w)
        out = []
        for yy in range(max(0, y - radius), min(h, y + radius + 1)):
            for xx in range(max(0, x - radius), min(w, x + radius + 1)):
                out.append(yy * w + xx)
        return out

    def structural_scores(self, features: torch.Tensor, dones: torch.Tensor | None, patch_grid_hw: tuple[int, int]) -> torch.Tensor:
        b, t, n, d = features.shape
        cur = F.normalize(features, dim=-1)
        scores = torch.zeros(b, t, n, device=features.device, dtype=features.dtype)
        neighbors = [self._local_neighbors(i, patch_grid_hw, self.local_matching_radius) for i in range(n)]
        for ti in range(1, t):
            prev = cur[:, ti - 1]
            now = cur[:, ti]
            raw = []
            for i in range(n):
                local_prev = prev[:, neighbors[i]]
                cos = (now[:, i : i + 1] * local_prev).sum(dim=-1)
                raw.append(1.0 - cos.max(dim=-1).values)
            scores[:, ti] = torch.stack(raw, dim=-1)
            if dones is not None:
                boundary = dones[:, ti - 1].bool()
                scores[boundary, ti] = 0.0
        return scores.clamp_min(0.0)

    def _apply_score_ema(self, scores: torch.Tensor, dones: torch.Tensor | None) -> torch.Tensor:
        b, t, n = scores.shape
        ema = torch.zeros_like(scores)
        ema[:, 0] = scores[:, 0]
        for ti in range(1, t):
            prev = ema[:, ti - 1]
            cur = self.score_ema_tau * prev + (1.0 - self.score_ema_tau) * scores[:, ti]
            if dones is not None:
                boundary = dones[:, ti - 1].bool().view(b, 1)
                cur = torch.where(boundary, scores[:, ti], cur)
            ema[:, ti] = cur
        return ema

    def _too_close(self, idx: int, selected: list[int], hw: tuple[int, int], radius: int) -> bool:
        if radius < 0:
            return False
        _, w = hw
        y, x = divmod(idx, w)
        for item in selected:
            yy, xx = divmod(item, w)
            if max(abs(y - yy), abs(x - xx)) <= radius:
                return True
        return False

    def _pick_scored(self, score: torch.Tensor, quota: int, selected: list[int], hw: tuple[int, int]) -> list[int]:
        if quota <= 0:
            return []
        order = torch.argsort(score, descending=True).detach().cpu().tolist()
        picks = []
        for radius in (self.diversity_radius, -1):
            for idx in order:
                if idx in selected or idx in picks:
                    continue
                if self._too_close(idx, selected + picks, hw, radius):
                    continue
                picks.append(idx)
                if len(picks) == quota:
                    return picks
        return picks

    def _pick_random(self, n: int, quota: int, selected: list[int], hw: tuple[int, int], device) -> list[int]:
        if quota <= 0:
            return []
        candidates = [i for i in range(n) if i not in selected]
        random.shuffle(candidates)
        picks = []
        for radius in (self.diversity_radius, -1):
            for idx in candidates:
                if idx in picks:
                    continue
                if self._too_close(idx, selected + picks, hw, radius):
                    continue
                picks.append(idx)
                if len(picks) == quota:
                    return picks
        return picks

    def _forward_fast(
        self,
        features: torch.Tensor,
        dones: torch.Tensor | None,
        pred_errors: torch.Tensor | None,
        saliency_scores: torch.Tensor | dict[str, torch.Tensor] | None,
        progress: float,
        patch_grid_hw: tuple[int, int],
    ) -> SelectorOutput:
        b, t, n, _ = features.shape
        quotas = self.quota_for_progress(float(progress))
        zero_score = torch.zeros(b, t, n, device=features.device, dtype=features.dtype)
        if quotas.get("structural", 0) > 0:
            structural = self._apply_score_ema(self.structural_scores(features, dones, patch_grid_hw), dones)
        else:
            structural = zero_score
        uncertainty = pred_errors if quotas.get("uncertainty", 0) > 0 and pred_errors is not None else zero_score
        if isinstance(saliency_scores, dict):
            value_score = saliency_scores.get("value", zero_score) if quotas.get("value", 0) > 0 else zero_score
            policy_score = saliency_scores.get("policy", zero_score) if quotas.get("policy", 0) > 0 else zero_score
        elif saliency_scores is None:
            value_score = zero_score
            policy_score = zero_score
        else:
            value_score = saliency_scores if quotas.get("value", 0) > 0 else zero_score
            policy_score = zero_score

        score_bank = {
            "structural": rank_normalize(structural) if quotas.get("structural", 0) > 0 else zero_score,
            "uncertainty": rank_normalize(uncertainty) if quotas.get("uncertainty", 0) > 0 else zero_score,
            "value": rank_normalize(value_score) if quotas.get("value", 0) > 0 else zero_score,
            "policy": rank_normalize(policy_score) if quotas.get("policy", 0) > 0 else zero_score,
        }
        selected_chunks: list[torch.Tensor] = []
        type_chunks: list[torch.Tensor] = []
        score_chunks: list[torch.Tensor] = []
        used = torch.zeros(b, t, n, dtype=torch.bool, device=features.device)
        count_stats = {name: 0 for name in ("structural", "uncertainty", "value", "policy", "random")}

        for name in ("structural", "uncertainty", "value", "policy"):
            quota = quotas.get(name, 0)
            if quota <= 0:
                continue
            masked = score_bank[name].masked_fill(used, torch.finfo(features.dtype).min)
            vals, idx = torch.topk(masked, k=quota, dim=-1)
            used.scatter_(-1, idx, True)
            selected_chunks.append(idx)
            type_chunks.append(torch.full_like(idx, TYPE_IDS[name]))
            score_chunks.append(vals)
            count_stats[name] = quota * b * t

        random_quota = self.sparse_k - sum(chunk.shape[-1] for chunk in selected_chunks)
        if random_quota > 0:
            rand = torch.rand(b, t, n, device=features.device, dtype=features.dtype).masked_fill(used, -1.0)
            _, idx = torch.topk(rand, k=random_quota, dim=-1)
            selected_chunks.append(idx)
            type_chunks.append(torch.full_like(idx, TYPE_IDS["random"]))
            score_chunks.append(torch.zeros(b, t, random_quota, device=features.device, dtype=features.dtype))
            count_stats["random"] = random_quota * b * t

        indices = torch.cat(selected_chunks, dim=-1) if selected_chunks else torch.empty(b, t, 0, dtype=torch.long, device=features.device)
        types = torch.cat(type_chunks, dim=-1) if type_chunks else torch.empty_like(indices)
        scores = torch.cat(score_chunks, dim=-1) if score_chunks else torch.empty(b, t, 0, device=features.device, dtype=features.dtype)
        assert indices.shape == (b, t, self.sparse_k), f"selector failed fixed K={self.sparse_k}, got {indices.shape}"
        stats = {f"k_{k}": v / max(1, b * t) for k, v in count_stats.items()}
        stats.update(
            {
                "score_struct_mean": float(structural.mean().detach().cpu()),
                "score_uncert_mean": float(uncertainty.mean().detach().cpu()),
                "score_value_mean": float(value_score.mean().detach().cpu()),
                "score_policy_mean": float(policy_score.mean().detach().cpu()),
            }
        )
        return SelectorOutput(indices.detach(), types.detach(), scores.detach(), stats)

    def forward(
        self,
        features: torch.Tensor,
        actions: torch.Tensor | None = None,
        rewards: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
        pred_errors: torch.Tensor | None = None,
        saliency_scores: torch.Tensor | dict[str, torch.Tensor] | None = None,
        progress: float = 0.0,
        patch_grid_hw: tuple[int, int] | None = None,
    ) -> SelectorOutput:
        assert features.dim() == 4, f"features must be [B,T,N,D], got {features.shape}"
        b, t, n, _ = features.shape
        if self.sparse_k == 0:
            empty_idx = torch.empty(b, t, 0, dtype=torch.long, device=features.device)
            empty_score = torch.empty(b, t, 0, dtype=features.dtype, device=features.device)
            return SelectorOutput(empty_idx, empty_idx.clone(), empty_score, {})
        if patch_grid_hw is None:
            patch_grid_hw = infer_grid_hw(n)
        assert patch_grid_hw[0] * patch_grid_hw[1] == n, f"grid {patch_grid_hw} does not match N={n}"
        if dones is not None:
            assert dones.shape[:2] == (b, t), f"dones must be [B,T], got {dones.shape}"
        if self.fast_topk:
            return self._forward_fast(features, dones, pred_errors, saliency_scores, progress, patch_grid_hw)
        quotas = self.quota_for_progress(float(progress))
        zero_score = torch.zeros(b, t, n, device=features.device, dtype=features.dtype)
        if quotas.get("structural", 0) > 0:
            structural = self._apply_score_ema(self.structural_scores(features, dones, patch_grid_hw), dones)
        else:
            structural = zero_score
        uncertainty = pred_errors if quotas.get("uncertainty", 0) > 0 and pred_errors is not None else zero_score
        if isinstance(saliency_scores, dict):
            value_score = saliency_scores.get("value", zero_score) if quotas.get("value", 0) > 0 else zero_score
            policy_score = saliency_scores.get("policy", zero_score) if quotas.get("policy", 0) > 0 else zero_score
        elif saliency_scores is None:
            value_score = zero_score
            policy_score = zero_score
        else:
            value_score = saliency_scores if quotas.get("value", 0) > 0 else zero_score
            policy_score = zero_score
        score_bank = {
            "structural": rank_normalize(structural) if quotas.get("structural", 0) > 0 else zero_score,
            "uncertainty": rank_normalize(uncertainty) if quotas.get("uncertainty", 0) > 0 else zero_score,
            "value": rank_normalize(value_score) if quotas.get("value", 0) > 0 else zero_score,
            "policy": rank_normalize(policy_score) if quotas.get("policy", 0) > 0 else zero_score,
        }
        indices = torch.zeros(b, t, self.sparse_k, dtype=torch.long, device=features.device)
        types = torch.zeros_like(indices)
        scores = torch.zeros(b, t, self.sparse_k, dtype=features.dtype, device=features.device)
        count_stats = {name: 0 for name in ("structural", "uncertainty", "value", "policy", "random")}
        for bi in range(b):
            for ti in range(t):
                selected: list[int] = []
                selected_types: list[int] = []
                selected_scores: list[float] = []
                for name in ("structural", "uncertainty", "value", "policy"):
                    quota = quotas.get(name, 0)
                    picks = self._pick_scored(score_bank[name][bi, ti], quota, selected, patch_grid_hw)
                    selected.extend(picks)
                    selected_types.extend([TYPE_IDS[name]] * len(picks))
                    selected_scores.extend([float(score_bank[name][bi, ti, p].detach().cpu()) for p in picks])
                    count_stats[name] += len(picks)
                random_quota = self.sparse_k - len(selected)
                picks = self._pick_random(n, random_quota, selected, patch_grid_hw, features.device)
                selected.extend(picks)
                selected_types.extend([TYPE_IDS["random"]] * len(picks))
                selected_scores.extend([0.0] * len(picks))
                count_stats["random"] += len(picks)
                assert len(selected) == self.sparse_k, f"selector failed fixed K={self.sparse_k}, got {len(selected)}"
                indices[bi, ti] = torch.tensor(selected, dtype=torch.long, device=features.device)
                types[bi, ti] = torch.tensor(selected_types, dtype=torch.long, device=features.device)
                scores[bi, ti] = torch.tensor(selected_scores, dtype=features.dtype, device=features.device)
        assert int(indices.min()) >= 0 and int(indices.max()) < n
        stats = {f"k_{k}": v / max(1, b * t) for k, v in count_stats.items()}
        stats.update(
            {
                "score_struct_mean": float(structural.mean().detach().cpu()),
                "score_uncert_mean": float(uncertainty.mean().detach().cpu()),
                "score_value_mean": float(value_score.mean().detach().cpu()),
                "score_policy_mean": float(policy_score.mean().detach().cpu()),
            }
        )
        LOG.debug("QuotaSelector features=%s selected=%s quotas=%s", tuple(features.shape), tuple(indices.shape), quotas)
        return SelectorOutput(indices.detach(), types.detach(), scores.detach(), stats)
