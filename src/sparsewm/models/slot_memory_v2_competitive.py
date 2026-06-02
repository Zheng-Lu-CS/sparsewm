from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn

from sparsewm.models.adapter import ResidualAdapter, TargetAdapterEMA, make_norm
from sparsewm.models.heads import ContinuationHead, FeatureHead, RewardHead, ValueHead
from sparsewm.models.transformer_wm import MemoryConditionedTransformer
from sparsewm.utils.tensor import assert_shape, infer_grid_hw

LOG = logging.getLogger(__name__)


class CompetitiveSlotUpdater(nn.Module):
    def __init__(
        self,
        num_patches: int,
        d_model: int = 512,
        num_slots: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        norm: str = "rmsnorm",
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_patches = int(num_patches)
        self.d_model = int(d_model)
        self.num_slots = int(num_slots)
        self.eps = float(eps)
        self.slot_init = nn.Parameter(torch.randn(num_slots, d_model) * 0.02)
        self.slot_id = nn.Parameter(torch.randn(num_slots, d_model) * 0.02)
        self.query_norm = make_norm(d_model, norm)
        self.key_norm = make_norm(d_model, norm)
        self.value_norm = make_norm(d_model, norm)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp_norm = make_norm(d_model, norm)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, d_model))

    def initial(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.slot_init.unsqueeze(0).expand(batch_size, -1, -1).to(device)

    def forward(self, prev_slots: torch.Tensor, patches: torch.Tensor, spatial_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, ks, d = prev_slots.shape
        assert ks == self.num_slots and d == self.d_model
        assert patches.shape == (b, self.num_patches, d)
        q = self.q_proj(self.query_norm(prev_slots + self.slot_id.unsqueeze(0)))
        k = self.k_proj(self.key_norm(patches + spatial_pos.unsqueeze(0)))
        v = self.v_proj(self.value_norm(patches))

        logits = torch.einsum("bnd,bkd->bnk", k, q) / math.sqrt(d)
        patch_to_slot = torch.softmax(logits, dim=-1)
        read_weights = patch_to_slot / patch_to_slot.sum(dim=1, keepdim=True).clamp_min(self.eps)
        read = torch.einsum("bnk,bnd->bkd", read_weights, v)

        new_slots = self.gru(read.reshape(b * ks, d), prev_slots.reshape(b * ks, d)).view(b, ks, d)
        new_slots = new_slots + self.mlp(self.mlp_norm(new_slots))
        attn_s = read_weights.transpose(1, 2).contiguous()
        assert_shape(new_slots, (b, ks, d), "competitive_dynamic_slots")
        assert_shape(attn_s, (b, ks, self.num_patches), "competitive_slot_attention")
        return new_slots, attn_s


class GlobalMeanGRU(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        num_global_slots: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        norm: str = "rmsnorm",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_global_slots = int(num_global_slots)
        self.global_init = nn.Parameter(torch.randn(num_global_slots, d_model) * 0.02)
        self.global_id = nn.Parameter(torch.randn(num_global_slots, d_model) * 0.02)
        self.input_norm = make_norm(d_model, norm)
        self.input_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.gru = nn.GRUCell(d_model, d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp_norm = make_norm(d_model, norm)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, d_model))

    def initial(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.global_init.unsqueeze(0).expand(batch_size, -1, -1).to(device)

    def forward(self, prev_global: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        b, kg, d = prev_global.shape
        assert kg == self.num_global_slots and d == self.d_model
        assert patches.dim() == 3 and patches.shape[0] == b and patches.shape[-1] == d
        summary = self.input_proj(self.input_norm(patches.mean(dim=1)))
        read = summary.unsqueeze(1) + self.global_id.unsqueeze(0)
        new_global = self.gru(read.reshape(b * kg, d), prev_global.reshape(b * kg, d)).view(b, kg, d)
        new_global = new_global + self.mlp(self.mlp_norm(new_global))
        assert_shape(new_global, (b, kg, d), "global_mean_gru_slots")
        return new_global


class SlotMemoryV2CompetitiveWorldModel(nn.Module):
    TYPE_PATCH = 0
    TYPE_DYNAMIC_SLOT = 1
    TYPE_GLOBAL_SLOT = 2
    TYPE_ACTION = 3
    TYPE_REWARD = 4
    TYPE_CONTINUE = 5
    TYPE_VALUE = 6

    def __init__(
        self,
        dino_dim: int,
        num_patches: int,
        num_actions: int,
        d_model: int = 512,
        adapter_hidden: int = 1024,
        adapter_alpha_init: float = 0.1,
        target_ema_tau: float = 0.99,
        dynamic_slots: int = 8,
        global_slots: int = 2,
        transformer_depth: int = 2,
        transformer_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm: str = "rmsnorm",
        reward_output_dim: int = 255,
        value_output_dim: int = 255,
        current_patch_dropout: float = 0.0,
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.num_patches = int(num_patches)
        self.num_actions = int(num_actions)
        self.d_model = int(d_model)
        self.dynamic_slots = int(dynamic_slots)
        self.global_slots = int(global_slots)
        self.current_patch_dropout = float(current_patch_dropout)
        self.patch_grid_hw = infer_grid_hw(num_patches)
        self.adapter = ResidualAdapter(dino_dim, d_model, adapter_hidden, adapter_alpha_init, norm=norm)
        self.target_adapter_ema = TargetAdapterEMA(self.adapter, tau=target_ema_tau)
        self.spatial_pos = nn.Parameter(torch.randn(num_patches, d_model) * 0.02)
        self.slot_token_id = nn.Parameter(torch.randn(dynamic_slots, d_model) * 0.02)
        self.global_token_id = nn.Parameter(torch.randn(global_slots, d_model) * 0.02)
        self.patch_mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.type_emb = nn.Embedding(7, d_model)
        self.action_emb = nn.Embedding(num_actions, d_model)
        self.readout_tokens = nn.Parameter(torch.randn(3, d_model) * 0.02)
        self.slot_updater = CompetitiveSlotUpdater(num_patches, d_model, dynamic_slots, mlp_ratio, dropout, norm)
        self.global_updater = GlobalMeanGRU(d_model, global_slots, mlp_ratio, dropout, norm)
        self.transformer = MemoryConditionedTransformer(d_model, transformer_depth, transformer_heads, mlp_ratio, dropout, attn_dropout, norm)
        self.heads = nn.ModuleDict(
            {
                "feature": FeatureHead(d_model),
                "reward": RewardHead(d_model, reward_output_dim),
                "continuation": ContinuationHead(d_model),
                "value": ValueHead(d_model, value_output_dim),
            }
        )
        self.mem_aux_head = nn.Sequential(make_norm(d_model, norm), nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    @property
    def total_tokens(self) -> int:
        return self.num_patches + self.dynamic_slots + self.global_slots + 1 + 3

    def initial_memory(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.slot_updater.initial(batch_size, device), self.global_updater.initial(batch_size, device)

    def update_memory(
        self,
        patches: torch.Tensor,
        slots: torch.Tensor,
        global_slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        new_slots, attn_s = self.slot_updater(slots, patches, self.spatial_pos)
        new_global = self.global_updater(global_slots, patches)
        return new_slots, new_global, attn_s, None

    def warm_start_memory(
        self,
        patches_seq: torch.Tensor,
        slots: torch.Tensor | None = None,
        global_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        b = patches_seq.shape[0]
        if slots is None or global_slots is None:
            slots, global_slots = self.initial_memory(b, patches_seq.device)
        last_attn_s = None
        for ti in range(patches_seq.shape[1]):
            slots, global_slots, last_attn_s, _ = self.update_memory(patches_seq[:, ti], slots, global_slots)
        return slots, global_slots, last_attn_s, None

    def _drop_current_patches(self, current: torch.Tensor, patch_dropout: float) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or patch_dropout <= 0.0:
            return current, torch.zeros((), device=current.device, dtype=current.dtype)
        b, n, d = current.shape
        rate = min(max(float(patch_dropout), 0.0), 1.0)
        mask = torch.rand(b, n, device=current.device) < rate
        all_masked = mask.all(dim=1)
        if all_masked.any():
            keep_idx = torch.randint(0, n, (int(all_masked.sum().item()),), device=current.device)
            mask[all_masked, keep_idx] = False
        mask_token = self.patch_mask_token.to(device=current.device, dtype=current.dtype).view(1, 1, d)
        masked = torch.where(mask.unsqueeze(-1), mask_token, current)
        return masked, mask.to(current.dtype).mean()

    def _memory_aux_prediction(self, slots: torch.Tensor, global_slots: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        b = slots.shape[0]
        slot_type = self.type_emb(torch.full((b, self.dynamic_slots), self.TYPE_DYNAMIC_SLOT, dtype=torch.long, device=slots.device))
        slot_tokens = slots + self.slot_token_id.unsqueeze(0) + slot_type
        global_type = self.type_emb(torch.full((b, self.global_slots), self.TYPE_GLOBAL_SLOT, dtype=torch.long, device=slots.device))
        global_tokens = global_slots + self.global_token_id.unsqueeze(0) + global_type
        action_type = self.type_emb(torch.full((b, 1), self.TYPE_ACTION, dtype=torch.long, device=slots.device))
        action_tokens = self.action_emb(actions.clamp_min(0).long()).unsqueeze(1) + action_type
        pooled = torch.cat([slot_tokens, global_tokens, action_tokens], dim=1).mean(dim=1)
        return self.mem_aux_head(pooled)

    def _tokens(
        self,
        current: torch.Tensor,
        slots: torch.Tensor,
        global_slots: torch.Tensor,
        actions: torch.Tensor,
        patch_dropout: float = 0.0,
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        b, n, d = current.shape
        assert current.shape == (b, self.num_patches, self.d_model)
        current_for_pred, dropout_rate = self._drop_current_patches(current, patch_dropout)
        patch_type = self.type_emb(torch.full((b, n), self.TYPE_PATCH, dtype=torch.long, device=current.device))
        patch_tokens = current_for_pred + self.spatial_pos.unsqueeze(0) + patch_type
        slot_type = self.type_emb(torch.full((b, self.dynamic_slots), self.TYPE_DYNAMIC_SLOT, dtype=torch.long, device=current.device))
        slot_tokens = slots + self.slot_token_id.unsqueeze(0) + slot_type
        global_type = self.type_emb(torch.full((b, self.global_slots), self.TYPE_GLOBAL_SLOT, dtype=torch.long, device=current.device))
        global_tokens = global_slots + self.global_token_id.unsqueeze(0) + global_type
        action_type = self.type_emb(torch.full((b, 1), self.TYPE_ACTION, dtype=torch.long, device=current.device))
        action_tokens = self.action_emb(actions.clamp_min(0).long()).unsqueeze(1) + action_type
        readout_ids = torch.tensor([self.TYPE_REWARD, self.TYPE_CONTINUE, self.TYPE_VALUE], dtype=torch.long, device=current.device)
        readout_tokens = self.readout_tokens.unsqueeze(0).expand(b, -1, -1) + self.type_emb(readout_ids).unsqueeze(0)
        tokens = torch.cat([patch_tokens, slot_tokens, global_tokens, action_tokens, readout_tokens], dim=1)
        pos = {
            "patch_slice": slice(0, n),
            "rew": n + self.dynamic_slots + self.global_slots + 1,
            "cont": n + self.dynamic_slots + self.global_slots + 2,
            "value": n + self.dynamic_slots + self.global_slots + 3,
        }
        assert_shape(tokens, (b, self.total_tokens, d), "slot_memory_v2_tokens")
        return tokens, pos, dropout_rate

    def predict_step(
        self,
        current: torch.Tensor,
        slots: torch.Tensor,
        global_slots: torch.Tensor,
        actions: torch.Tensor,
        patch_dropout: float = 0.0,
    ) -> dict:
        tokens, pos, actual_dropout = self._tokens(current, slots, global_slots, actions, patch_dropout=patch_dropout)
        hidden = self.transformer(tokens)
        pred_next = self.heads["feature"](hidden[:, pos["patch_slice"], :])
        reward = self.heads["reward"](hidden[:, pos["rew"]])
        cont = self.heads["continuation"](hidden[:, pos["cont"]])
        value = self.heads["value"](hidden[:, pos["value"]])
        return {
            "pred_next_features": pred_next,
            "reward": reward,
            "continue": cont,
            "value": value,
            "pred_global_next": self._memory_aux_prediction(slots, global_slots, actions),
            "current_patch_dropout_rate": actual_dropout,
            "memory": {
                "memory_mode": "slot_memory_v2_competitive",
                "total_tokens": self.total_tokens,
                "dynamic_slots": self.dynamic_slots,
                "global_slots": self.global_slots,
            },
        }

    def forward(self, dino_features: torch.Tensor, actions: torch.Tensor, rewards=None, dones=None, progress: float = 0.0) -> dict:
        assert dino_features.dim() == 4, f"dino_features must be [B,T+1,N,D], got {dino_features.shape}"
        b, s, n, d = dino_features.shape
        assert n == self.num_patches and d == self.dino_dim
        t = s - 1
        assert actions.shape == (b, t), f"actions must be [B,{t}], got {actions.shape}"
        adapted = self.adapter(dino_features[:, :t])
        current = adapted[:, -1]
        slots, global_slots = self.initial_memory(b, dino_features.device)
        if t > 1:
            slots, global_slots, _, _ = self.warm_start_memory(adapted[:, : t - 1], slots, global_slots)
        patch_dropout = self.current_patch_dropout if self.training else 0.0
        out = self.predict_step(current, slots, global_slots, actions[:, -1], patch_dropout=patch_dropout)
        new_slots, new_global, attn_s, _ = self.update_memory(current, slots, global_slots)
        out.update(
            {
                "adapted_context": adapted,
                "current_patches": current,
                "prev_patches": adapted[:, -2] if t > 1 else None,
                "slots_prev": slots,
                "global_prev": global_slots,
                "slots": new_slots,
                "global": new_global,
                "attn_s": attn_s,
                "attn_g": None,
            }
        )
        LOG.debug("SlotMemoryV2CompetitiveWorldModel pred=%s tokens=%d", tuple(out["pred_next_features"].shape), self.total_tokens)
        return out

    @torch.no_grad()
    def target_next_features(self, dino_features_next: torch.Tensor) -> torch.Tensor:
        return self.target_adapter_ema(dino_features_next)

    @torch.no_grad()
    def update_target(self) -> float:
        return self.target_adapter_ema.update(self.adapter)
