from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from sparsewm.models.adapter import make_norm
from sparsewm.utils.tensor import assert_shape, gather_patches

LOG = logging.getLogger(__name__)


@dataclass
class MemoryOutput:
    tokens: torch.Tensor
    metadata: dict


class SparseMemoryBuilder(nn.Module):
    TYPE_CURRENT_DENSE = 0
    TYPE_HISTORY_GLOBAL = 1
    TYPE_ACTION = 7
    TYPE_REW = 8
    TYPE_CONT = 9
    TYPE_VALUE = 10
    TYPE_POLICY = 11

    def __init__(
        self,
        num_patches: int,
        d_model: int = 512,
        history_length: int = 8,
        sparse_k: int = 24,
        num_actions: int = 18,
        use_current_dense: bool = True,
        use_action_tokens: bool = True,
        norm: str = "rmsnorm",
    ):
        super().__init__()
        self.num_patches = int(num_patches)
        self.d_model = int(d_model)
        self.history_length = int(history_length)
        self.sparse_k = int(sparse_k)
        self.use_current_dense = bool(use_current_dense)
        self.use_action_tokens = bool(use_action_tokens)
        self.spatial_pos = nn.Parameter(torch.randn(num_patches, d_model) * 0.02)
        self.time_emb = nn.Embedding(history_length + 1, d_model)
        self.type_emb = nn.Embedding(12, d_model)
        self.action_emb = nn.Embedding(num_actions, d_model)
        self.score_emb = nn.Linear(1, d_model)
        self.readout_tokens = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.final_norm = make_norm(d_model, norm)

    @property
    def fixed_length(self) -> int:
        readouts = 4
        current = self.num_patches if self.use_current_dense else 0
        history = self.history_length * (1 + self.sparse_k)
        actions = self.history_length + 1 if self.use_action_tokens else 0
        return readouts + current + history + actions

    def _add_patch_embeddings(
        self,
        content: torch.Tensor,
        pos_idx: torch.Tensor,
        dt: int,
        type_ids: torch.Tensor,
        scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, k, d = content.shape
        assert d == self.d_model
        assert pos_idx.shape == (b, k)
        assert type_ids.shape == (b, k)
        time = self.time_emb(torch.full((b, k), dt, dtype=torch.long, device=content.device))
        pos = self.spatial_pos[pos_idx.long()]
        typ = self.type_emb(type_ids.long())
        if scores is None:
            score_rank = torch.zeros(b, k, 1, device=content.device, dtype=content.dtype)
        else:
            assert scores.shape == (b, k)
            score_rank = scores.unsqueeze(-1).to(content.dtype)
        return content + pos + time + typ + self.score_emb(score_rank)

    def forward(
        self,
        adapted_features: torch.Tensor,
        selected_indices: torch.Tensor,
        selected_types: torch.Tensor,
        selected_scores: torch.Tensor,
        actions: torch.Tensor,
        current_t: int | None = None,
    ) -> MemoryOutput:
        assert adapted_features.dim() == 4, f"adapted_features must be [B,T,N,D], got {adapted_features.shape}"
        b, t, n, d = adapted_features.shape
        assert n == self.num_patches and d == self.d_model
        if current_t is None:
            current_t = t - 1
        assert 0 <= current_t < t, f"current_t={current_t} invalid for T={t}"
        assert selected_indices.shape[:2] == (b, t), f"selected_indices must be [B,T,K], got {selected_indices.shape}"
        assert selected_indices.shape[-1] == self.sparse_k
        assert actions.shape[0] == b and actions.shape[1] > current_t, f"actions must cover current_t, got {actions.shape}"
        tokens: list[torch.Tensor] = []
        used_feature_indices: list[int] = []

        readout_type_ids = torch.tensor(
            [self.TYPE_REW, self.TYPE_CONT, self.TYPE_VALUE, self.TYPE_POLICY],
            dtype=torch.long,
            device=adapted_features.device,
        )
        readouts = self.readout_tokens.unsqueeze(0).expand(b, -1, -1) + self.type_emb(readout_type_ids).unsqueeze(0)
        tokens.append(readouts)
        readout_positions = {"rew": 0, "cont": 1, "value": 2, "policy": 3}
        cursor = 4

        current_slice = None
        if self.use_current_dense:
            current = adapted_features[:, current_t]
            pos = torch.arange(n, device=adapted_features.device).view(1, n).expand(b, -1)
            type_ids = torch.full((b, n), self.TYPE_CURRENT_DENSE, dtype=torch.long, device=adapted_features.device)
            current_tokens = self._add_patch_embeddings(current, pos, dt=0, type_ids=type_ids)
            tokens.append(current_tokens)
            current_slice = slice(cursor, cursor + n)
            cursor += n
            used_feature_indices.append(current_t)

        history_count = 0
        for dt in range(1, self.history_length + 1):
            tau = current_t - dt
            if tau >= 0:
                frame = adapted_features[:, tau]
                global_token = frame.mean(dim=1, keepdim=True)
                idx = selected_indices[:, tau]
                typ = selected_types[:, tau]
                scr = selected_scores[:, tau]
                selected = gather_patches(frame, idx) if self.sparse_k > 0 else frame[:, :0]
                used_feature_indices.append(tau)
            else:
                global_token = torch.zeros(b, 1, d, device=adapted_features.device, dtype=adapted_features.dtype)
                idx = torch.zeros(b, self.sparse_k, dtype=torch.long, device=adapted_features.device)
                typ = torch.full((b, self.sparse_k), 6, dtype=torch.long, device=adapted_features.device)
                scr = torch.zeros(b, self.sparse_k, device=adapted_features.device, dtype=adapted_features.dtype)
                selected = torch.zeros(b, self.sparse_k, d, device=adapted_features.device, dtype=adapted_features.dtype)
            global_pos = torch.zeros(b, 1, dtype=torch.long, device=adapted_features.device)
            global_type = torch.full((b, 1), self.TYPE_HISTORY_GLOBAL, dtype=torch.long, device=adapted_features.device)
            tokens.append(self._add_patch_embeddings(global_token, global_pos, dt=dt, type_ids=global_type))
            if self.sparse_k > 0:
                tokens.append(self._add_patch_embeddings(selected, idx, dt=dt, type_ids=typ, scores=scr))
            history_count += 1 + self.sparse_k

        action_count = 0
        if self.use_action_tokens:
            for dt in range(self.history_length, -1, -1):
                tau = current_t - dt
                if tau >= 0:
                    action = actions[:, tau].clamp_min(0).long()
                else:
                    action = torch.zeros(b, dtype=torch.long, device=adapted_features.device)
                action_content = self.action_emb(action).unsqueeze(1)
                time = self.time_emb(torch.full((b, 1), dt, dtype=torch.long, device=adapted_features.device))
                typ = self.type_emb(torch.full((b, 1), self.TYPE_ACTION, dtype=torch.long, device=adapted_features.device))
                tokens.append(action_content + time + typ)
                action_count += 1

        out = self.final_norm(torch.cat(tokens, dim=1))
        assert_shape(out, (b, self.fixed_length, d), "memory_tokens")
        metadata = {
            "readout_positions": readout_positions,
            "current_token_slice": current_slice,
            "num_current_tokens": n if self.use_current_dense else 0,
            "num_history_tokens": history_count,
            "num_action_tokens": action_count,
            "total_tokens": out.shape[1],
            "memory_mode": "sparse_history",
            "token_reduction_vs_full_history": (
                4 + n + self.history_length * n + (self.history_length + 1 if self.use_action_tokens else 0)
            )
            / max(1, out.shape[1]),
            "used_feature_indices": sorted(set(used_feature_indices)),
            "current_t": current_t,
        }
        LOG.debug("SparseMemoryBuilder features=%s tokens=%s metadata=%s", tuple(adapted_features.shape), tuple(out.shape), metadata)
        return MemoryOutput(out, metadata)


class FullHistoryMemoryBuilder(SparseMemoryBuilder):
    """Baseline memory: current dense frame plus H complete dense historical frames."""

    @property
    def fixed_length(self) -> int:
        readouts = 4
        current = self.num_patches if self.use_current_dense else 0
        history = self.history_length * self.num_patches
        actions = self.history_length + 1 if self.use_action_tokens else 0
        return readouts + current + history + actions

    def forward(
        self,
        adapted_features: torch.Tensor,
        selected_indices: torch.Tensor,
        selected_types: torch.Tensor,
        selected_scores: torch.Tensor,
        actions: torch.Tensor,
        current_t: int | None = None,
    ) -> MemoryOutput:
        assert adapted_features.dim() == 4, f"adapted_features must be [B,T,N,D], got {adapted_features.shape}"
        b, t, n, d = adapted_features.shape
        assert n == self.num_patches and d == self.d_model
        if current_t is None:
            current_t = t - 1
        assert 0 <= current_t < t, f"current_t={current_t} invalid for T={t}"
        assert actions.shape[0] == b and actions.shape[1] > current_t, f"actions must cover current_t, got {actions.shape}"

        tokens: list[torch.Tensor] = []
        used_feature_indices: list[int] = []
        readout_type_ids = torch.tensor(
            [self.TYPE_REW, self.TYPE_CONT, self.TYPE_VALUE, self.TYPE_POLICY],
            dtype=torch.long,
            device=adapted_features.device,
        )
        readouts = self.readout_tokens.unsqueeze(0).expand(b, -1, -1) + self.type_emb(readout_type_ids).unsqueeze(0)
        tokens.append(readouts)
        readout_positions = {"rew": 0, "cont": 1, "value": 2, "policy": 3}
        cursor = 4

        current_slice = None
        if self.use_current_dense:
            current = adapted_features[:, current_t]
            pos = torch.arange(n, device=adapted_features.device).view(1, n).expand(b, -1)
            type_ids = torch.full((b, n), self.TYPE_CURRENT_DENSE, dtype=torch.long, device=adapted_features.device)
            current_tokens = self._add_patch_embeddings(current, pos, dt=0, type_ids=type_ids)
            tokens.append(current_tokens)
            current_slice = slice(cursor, cursor + n)
            cursor += n
            used_feature_indices.append(current_t)

        history_count = 0
        full_pos = torch.arange(n, device=adapted_features.device).view(1, n).expand(b, -1)
        full_type = torch.full((b, n), self.TYPE_HISTORY_GLOBAL, dtype=torch.long, device=adapted_features.device)
        for dt in range(1, self.history_length + 1):
            tau = current_t - dt
            if tau >= 0:
                frame = adapted_features[:, tau]
                used_feature_indices.append(tau)
            else:
                frame = torch.zeros(b, n, d, device=adapted_features.device, dtype=adapted_features.dtype)
            tokens.append(self._add_patch_embeddings(frame, full_pos, dt=dt, type_ids=full_type))
            history_count += n

        action_count = 0
        if self.use_action_tokens:
            for dt in range(self.history_length, -1, -1):
                tau = current_t - dt
                if tau >= 0:
                    action = actions[:, tau].clamp_min(0).long()
                else:
                    action = torch.zeros(b, dtype=torch.long, device=adapted_features.device)
                action_content = self.action_emb(action).unsqueeze(1)
                time = self.time_emb(torch.full((b, 1), dt, dtype=torch.long, device=adapted_features.device))
                typ = self.type_emb(torch.full((b, 1), self.TYPE_ACTION, dtype=torch.long, device=adapted_features.device))
                tokens.append(action_content + time + typ)
                action_count += 1

        out = self.final_norm(torch.cat(tokens, dim=1))
        assert_shape(out, (b, self.fixed_length, d), "full_history_memory_tokens")
        metadata = {
            "readout_positions": readout_positions,
            "current_token_slice": current_slice,
            "num_current_tokens": n if self.use_current_dense else 0,
            "num_history_tokens": history_count,
            "num_action_tokens": action_count,
            "total_tokens": out.shape[1],
            "memory_mode": "full_history",
            "token_reduction_vs_full_history": 1.0,
            "used_feature_indices": sorted(set(used_feature_indices)),
            "current_t": current_t,
        }
        LOG.debug("FullHistoryMemoryBuilder features=%s tokens=%s metadata=%s", tuple(adapted_features.shape), tuple(out.shape), metadata)
        return MemoryOutput(out, metadata)


class CurrentOnlyMemoryBuilder(SparseMemoryBuilder):
    """Baseline memory: current dense frame only, with one current action token."""

    @property
    def fixed_length(self) -> int:
        readouts = 4
        current = self.num_patches if self.use_current_dense else 0
        actions = 1 if self.use_action_tokens else 0
        return readouts + current + actions

    def forward(
        self,
        adapted_features: torch.Tensor,
        selected_indices: torch.Tensor,
        selected_types: torch.Tensor,
        selected_scores: torch.Tensor,
        actions: torch.Tensor,
        current_t: int | None = None,
    ) -> MemoryOutput:
        assert adapted_features.dim() == 4, f"adapted_features must be [B,T,N,D], got {adapted_features.shape}"
        b, t, n, d = adapted_features.shape
        assert n == self.num_patches and d == self.d_model
        if current_t is None:
            current_t = t - 1
        assert 0 <= current_t < t, f"current_t={current_t} invalid for T={t}"
        assert actions.shape[0] == b and actions.shape[1] > current_t, f"actions must cover current_t, got {actions.shape}"

        tokens: list[torch.Tensor] = []
        readout_type_ids = torch.tensor(
            [self.TYPE_REW, self.TYPE_CONT, self.TYPE_VALUE, self.TYPE_POLICY],
            dtype=torch.long,
            device=adapted_features.device,
        )
        readouts = self.readout_tokens.unsqueeze(0).expand(b, -1, -1) + self.type_emb(readout_type_ids).unsqueeze(0)
        tokens.append(readouts)
        readout_positions = {"rew": 0, "cont": 1, "value": 2, "policy": 3}
        cursor = 4

        current_slice = None
        if self.use_current_dense:
            current = adapted_features[:, current_t]
            pos = torch.arange(n, device=adapted_features.device).view(1, n).expand(b, -1)
            type_ids = torch.full((b, n), self.TYPE_CURRENT_DENSE, dtype=torch.long, device=adapted_features.device)
            current_tokens = self._add_patch_embeddings(current, pos, dt=0, type_ids=type_ids)
            tokens.append(current_tokens)
            current_slice = slice(cursor, cursor + n)
            cursor += n

        action_count = 0
        if self.use_action_tokens:
            action = actions[:, current_t].clamp_min(0).long()
            action_content = self.action_emb(action).unsqueeze(1)
            time = self.time_emb(torch.zeros(b, 1, dtype=torch.long, device=adapted_features.device))
            typ = self.type_emb(torch.full((b, 1), self.TYPE_ACTION, dtype=torch.long, device=adapted_features.device))
            tokens.append(action_content + time + typ)
            action_count = 1

        out = self.final_norm(torch.cat(tokens, dim=1))
        assert_shape(out, (b, self.fixed_length, d), "current_only_memory_tokens")
        full_history_tokens = 4 + n + self.history_length * n + (self.history_length + 1 if self.use_action_tokens else 0)
        metadata = {
            "readout_positions": readout_positions,
            "current_token_slice": current_slice,
            "num_current_tokens": n if self.use_current_dense else 0,
            "num_history_tokens": 0,
            "num_action_tokens": action_count,
            "total_tokens": out.shape[1],
            "memory_mode": "current_only",
            "token_reduction_vs_full_history": full_history_tokens / max(1, out.shape[1]),
            "used_feature_indices": [current_t],
            "current_t": current_t,
        }
        LOG.debug("CurrentOnlyMemoryBuilder features=%s tokens=%s metadata=%s", tuple(adapted_features.shape), tuple(out.shape), metadata)
        return MemoryOutput(out, metadata)
