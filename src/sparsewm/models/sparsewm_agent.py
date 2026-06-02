from __future__ import annotations

import logging

import torch
import torch.nn as nn

from sparsewm.models.adapter import ResidualAdapter, TargetAdapterEMA
from sparsewm.models.heads import build_heads
from sparsewm.models.memory import CurrentOnlyMemoryBuilder, FullHistoryMemoryBuilder, SparseMemoryBuilder
from sparsewm.models.selector import QuotaSelector, SelectorOutput
from sparsewm.models.transformer_wm import MemoryConditionedTransformer
from sparsewm.utils.tensor import assert_shape, infer_grid_hw

LOG = logging.getLogger(__name__)


class SparseWMModel(nn.Module):
    def __init__(
        self,
        dino_dim: int,
        num_patches: int,
        num_actions: int,
        d_model: int = 512,
        adapter_hidden: int = 1024,
        adapter_alpha_init: float = 0.1,
        target_ema_tau: float = 0.99,
        history_length: int = 8,
        sparse_k: int = 24,
        transformer_depth: int = 2,
        transformer_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm: str = "rmsnorm",
        reward_output_dim: int = 255,
        value_output_dim: int = 255,
        selector_kwargs: dict | None = None,
        memory_mode: str = "sparse_history",
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.num_patches = int(num_patches)
        self.num_actions = int(num_actions)
        self.d_model = int(d_model)
        self.memory_mode = memory_mode
        self.patch_grid_hw = infer_grid_hw(num_patches)
        self.adapter = ResidualAdapter(dino_dim, d_model, adapter_hidden, adapter_alpha_init, norm=norm)
        self.target_adapter_ema = TargetAdapterEMA(self.adapter, tau=target_ema_tau)
        selector_kwargs = selector_kwargs or {}
        self.selector = QuotaSelector(sparse_k=sparse_k, **selector_kwargs)
        if memory_mode == "full_history":
            memory_cls = FullHistoryMemoryBuilder
        elif memory_mode == "current_only":
            memory_cls = CurrentOnlyMemoryBuilder
        else:
            memory_cls = SparseMemoryBuilder
        self.memory = memory_cls(
            num_patches=num_patches,
            d_model=d_model,
            history_length=history_length,
            sparse_k=sparse_k,
            num_actions=num_actions,
            norm=norm,
        )
        self.transformer = MemoryConditionedTransformer(
            d_model=d_model,
            depth=transformer_depth,
            num_heads=transformer_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            norm=norm,
        )
        self.heads = build_heads(d_model, num_actions, reward_output_dim, value_output_dim)

    def _predict_from_adapted(
        self,
        adapted: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
        progress: float = 0.0,
        pred_errors: torch.Tensor | None = None,
        saliency_scores: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | dict]:
        assert adapted.dim() == 4, f"adapted must be [B,T,N,D], got {adapted.shape}"
        b, t, n, d = adapted.shape
        assert n == self.num_patches and d == self.d_model
        assert actions.shape == (b, t), f"actions must be [B,{t}], got {actions.shape}"
        if dones is None:
            dones = torch.zeros(b, t, dtype=torch.bool, device=adapted.device)
        else:
            assert dones.shape == (b, t), f"dones must be [B,{t}], got {dones.shape}"
        if self.memory_mode == "full_history":
            idx = torch.arange(n, device=adapted.device).view(1, 1, n).expand(b, t, -1)
            selector_out = SelectorOutput(
                selected_indices=idx.detach(),
                selected_types=torch.full_like(idx, 1),
                selected_scores=torch.ones(b, t, n, device=adapted.device, dtype=adapted.dtype),
                stats={
                    "k_structural": 0.0,
                    "k_uncertainty": 0.0,
                    "k_value": 0.0,
                    "k_policy": 0.0,
                    "k_random": 0.0,
                },
            )
        else:
            selector_out = self.selector(
                adapted,
                actions=actions,
                rewards=rewards,
                dones=dones,
                pred_errors=pred_errors,
                saliency_scores=saliency_scores,
                progress=progress,
                patch_grid_hw=self.patch_grid_hw,
            )
        memory_out = self.memory(
            adapted,
            selector_out.selected_indices,
            selector_out.selected_types,
            selector_out.selected_scores,
            actions=actions,
            current_t=t - 1,
        )
        hidden = self.transformer(memory_out.tokens)
        pos = memory_out.metadata["readout_positions"]
        current_slice = memory_out.metadata["current_token_slice"]
        assert current_slice is not None, "current dense tokens are required for feature prediction"
        y_current = hidden[:, current_slice, :]
        pred_next = self.heads["feature"](y_current)
        reward = self.heads["reward"](hidden[:, pos["rew"]])
        cont = self.heads["continuation"](hidden[:, pos["cont"]])
        value = self.heads["value"](hidden[:, pos["value"]])
        policy = self.heads["policy"](hidden[:, pos["policy"]])
        assert_shape(pred_next, (b, n, self.d_model), "pred_next_features")
        return {
            "pred_next_features": pred_next,
            "reward": reward,
            "continue": cont,
            "value": value,
            "policy": policy,
            "adapted_context": adapted,
            "selector": selector_out,
            "memory": memory_out.metadata,
        }

    def forward(
        self,
        dino_features: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
        progress: float = 0.0,
        pred_errors: torch.Tensor | None = None,
        saliency_scores: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | dict]:
        assert dino_features.dim() == 4, f"dino_features must be [B,T+1,N,D], got {dino_features.shape}"
        b, s, n, d = dino_features.shape
        assert n == self.num_patches and d == self.dino_dim
        t = s - 1
        assert actions.shape == (b, t), f"actions must be [B,{t}], got {actions.shape}"
        if dones is None:
            dones = torch.zeros(b, t, dtype=torch.bool, device=dino_features.device)
        else:
            assert dones.shape == (b, t), f"dones must be [B,{t}], got {dones.shape}"
        context_features = dino_features[:, :t]
        adapted = self.adapter(context_features)
        outputs = self._predict_from_adapted(
            adapted,
            actions,
            rewards=rewards,
            dones=dones,
            progress=progress,
            pred_errors=pred_errors,
            saliency_scores=saliency_scores,
        )
        LOG.debug(
            "SparseWMModel pred=%s reward=%s cont=%s value=%s policy=%s",
            outputs["pred_next_features"].shape,
            outputs["reward"].shape,
            outputs["continue"].shape,
            outputs["value"].shape,
            outputs["policy"].shape,
        )
        return outputs

    def forward_adapted(
        self,
        adapted_context: torch.Tensor,
        actions: torch.Tensor,
        dones: torch.Tensor | None = None,
        progress: float = 1.0,
    ) -> dict[str, torch.Tensor | dict]:
        return self._predict_from_adapted(adapted_context, actions, dones=dones, progress=progress)

    @torch.no_grad()
    def target_next_features(self, dino_features_next: torch.Tensor) -> torch.Tensor:
        return self.target_adapter_ema(dino_features_next)

    @torch.no_grad()
    def update_target(self) -> float:
        return self.target_adapter_ema.update(self.adapter)
