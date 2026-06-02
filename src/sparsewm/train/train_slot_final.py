from __future__ import annotations

import argparse
import contextlib
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from sparsewm.losses.feature_losses import cosine_feature_loss, local_correspondence_loss
from sparsewm.losses.rl_losses import continuation_loss
from sparsewm.losses.symlog_twohot import SymLogTwoHot
from sparsewm.models.slot_memory_wm import SlotMemoryWorldModel
from sparsewm.train.train_wm import (
    _amp_context,
    _build_dataset,
    _make_loader,
    _model_feature_window,
    _multistep_feature_weights,
    _scalar_or_twohot_loss,
    _split_dataset_indices,
)
from sparsewm.utils.config import load_config, save_config
from sparsewm.utils.logging import configure_logging, get_logger
from sparsewm.utils.schedules import cosine_with_warmup
from sparsewm.utils.seed import seed_everything


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def _make_model(cfg: dict, dataset) -> SlotMemoryWorldModel:
    _, num_patches, dino_dim = dataset.features.shape
    model_cfg = cfg["model"]
    slot_cfg = cfg["slot_memory"]
    loss_cfg = cfg["loss"]
    return SlotMemoryWorldModel(
        dino_dim=dino_dim,
        num_patches=num_patches,
        num_actions=int(dataset.data.get("num_actions", cfg.get("num_actions", 6))),
        d_model=int(model_cfg["d_model"]),
        adapter_hidden=int(cfg["adapter"]["hidden_dim"]),
        adapter_alpha_init=float(cfg["adapter"]["alpha_init"]),
        target_ema_tau=float(cfg["adapter"]["target_ema_tau"]),
        dynamic_slots=int(slot_cfg.get("dynamic_slots", 24)),
        global_slots=int(slot_cfg.get("global_slots", 2)),
        transformer_depth=int(model_cfg["transformer_depth"]),
        transformer_heads=int(model_cfg["transformer_heads"]),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
        norm=model_cfg.get("norm", "rmsnorm"),
        reward_output_dim=int(loss_cfg.get("twohot_bins", 255)) if loss_cfg.get("symlog_twohot", True) else 1,
        value_output_dim=int(loss_cfg.get("twohot_bins", 255)) if loss_cfg.get("symlog_twohot", True) else 1,
    )


def _normalize_distribution(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp_min(0.0) + eps
    return x / x.sum(dim=-1, keepdim=True).clamp_min(eps)


def _structural_scores(current: torch.Tensor, prev: torch.Tensor, hw: tuple[int, int], radius: int = 1) -> torch.Tensor:
    b, n, _ = current.shape
    h, w = hw
    cur = F.normalize(current, dim=-1)
    prv = F.normalize(prev, dim=-1)
    scores = []
    for idx in range(n):
        y, x = divmod(idx, w)
        neigh = []
        for yy in range(max(0, y - radius), min(h, y + radius + 1)):
            for xx in range(max(0, x - radius), min(w, x + radius + 1)):
                neigh.append(yy * w + xx)
        local_prev = prv[:, neigh]
        cos = (cur[:, idx : idx + 1] * local_prev).sum(dim=-1)
        scores.append(1.0 - cos.max(dim=-1).values)
    return torch.stack(scores, dim=-1).clamp_min(0.0)


def _structural_prior_loss(outputs: dict, cfg: dict, progress: float, hw: tuple[int, int]) -> tuple[torch.Tensor, float]:
    device = outputs["attn_s"].device
    if not cfg.get("slot_memory", {}).get("structural_prior", False):
        return torch.zeros((), device=device), 0.0
    prev = outputs.get("prev_patches")
    if prev is None:
        return torch.zeros((), device=device), 0.0
    prior_cfg = cfg.get("slot_memory", {}).get("structural_prior_schedule", {})
    start = float(prior_cfg.get("start", 0.20))
    end = float(prior_cfg.get("end", 0.50))
    max_weight = float(prior_cfg.get("max_weight", 0.05))
    if progress < start:
        weight = 0.0
    elif progress < end:
        weight = max_weight * (progress - start) / max(1e-6, end - start)
    else:
        weight = max_weight
    scores = _structural_scores(
        outputs["current_patches"],
        prev,
        hw,
        radius=int(cfg.get("loss", {}).get("local_corr_radius", 1)),
    )
    s_bar = _normalize_distribution(scores)
    a_sum = _normalize_distribution(outputs["attn_s"].sum(dim=1))
    kl = (s_bar * (s_bar.clamp_min(1e-6).log() - a_sum.clamp_min(1e-6).log())).sum(dim=-1)
    return (kl / math.log(outputs["current_patches"].shape[1])).mean(), weight


def _diversity_loss(slots: torch.Tensor) -> torch.Tensor:
    b, k, _ = slots.shape
    if k <= 1:
        return torch.zeros((), device=slots.device)
    norm = F.normalize(slots, dim=-1)
    cos = torch.matmul(norm, norm.transpose(1, 2))
    mask = ~torch.eye(k, dtype=torch.bool, device=slots.device).unsqueeze(0)
    return cos.pow(2)[mask.expand(b, -1, -1)].mean()


def _overlap_loss(attn_s: torch.Tensor) -> torch.Tensor:
    b, k, _ = attn_s.shape
    if k <= 1:
        return torch.zeros((), device=attn_s.device)
    overlap = torch.matmul(attn_s, attn_s.transpose(1, 2))
    mask = ~torch.eye(k, dtype=torch.bool, device=attn_s.device).unsqueeze(0)
    return overlap[mask.expand(b, -1, -1)].mean()


def _global_entropy_loss(attn_g: torch.Tensor) -> torch.Tensor:
    n = attn_g.shape[-1]
    p = attn_g.clamp_min(1e-6)
    entropy = -(p * p.log()).sum(dim=-1) / math.log(n)
    return 1.0 - entropy.mean()


def _update_loss_ema(ema: dict[str, float], raw: dict[str, torch.Tensor], tau: float) -> dict[str, float]:
    for key, value in raw.items():
        scalar = float(value.detach().float().cpu())
        if key not in ema:
            ema[key] = scalar
        else:
            ema[key] = tau * ema[key] + (1.0 - tau) * scalar
    return ema


def _loss_bundle(
    model: SlotMemoryWorldModel,
    outputs: dict,
    features: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    cfg: dict,
    twohot: SymLogTwoHot | None,
    loss_ema: dict[str, float],
    progress: float,
    update_ema: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    loss_cfg = cfg["loss"]
    target_next = model.target_next_features(features[:, -1])
    loss_feat = cosine_feature_loss(outputs["pred_next_features"], target_next)
    loss_corr = local_correspondence_loss(
        outputs["pred_next_features"],
        target_next,
        radius=int(loss_cfg.get("local_corr_radius", 1)),
        lambda_pos=float(loss_cfg.get("local_corr_lambda_pos", 0.05)),
    )
    loss_reward = _scalar_or_twohot_loss(outputs["reward"], rewards[:, -1], twohot)
    loss_continue = continuation_loss(outputs["continue"], dones[:, -1])
    value_target = rewards.flip(1).cumsum(dim=1).flip(1)[:, -1]
    loss_value = _scalar_or_twohot_loss(outputs["value"], value_target, twohot)
    raw = {"reward": loss_reward, "continue": loss_continue, "value": loss_value}
    if update_ema:
        _update_loss_ema(loss_ema, raw, float(loss_cfg.get("loss_ema_tau", 0.99)))
    eps = float(loss_cfg.get("loss_ema_eps", 1e-6))
    reward_norm = loss_reward / max(eps, loss_ema.get("reward", float(loss_reward.detach().cpu())))
    continue_norm = loss_continue / max(eps, loss_ema.get("continue", float(loss_continue.detach().cpu())))
    value_norm = loss_value / max(eps, loss_ema.get("value", float(loss_value.detach().cpu())))
    loss_pred = (
        float(loss_cfg.get("feature_weight", 1.0)) * loss_feat
        + float(loss_cfg.get("corr_feature_weight", 0.2)) * loss_corr
        + float(loss_cfg.get("reward_norm_weight", 0.1)) * reward_norm
        + float(loss_cfg.get("continue_norm_weight", 0.1)) * continue_norm
        + float(loss_cfg.get("value_norm_weight", 0.1)) * value_norm
    )
    loss_struct, lambda_struct = _structural_prior_loss(outputs, cfg, progress, model.patch_grid_hw)
    loss_div = _diversity_loss(outputs["slots"])
    loss_overlap = _overlap_loss(outputs["attn_s"])
    loss_global = _global_entropy_loss(outputs["attn_g"])
    total = (
        loss_pred
        + lambda_struct * loss_struct
        + float(loss_cfg.get("diversity_weight", 0.01)) * loss_div
        + float(loss_cfg.get("overlap_weight", 0.01)) * loss_overlap
        + float(loss_cfg.get("global_entropy_weight", 0.01)) * loss_global
    )
    losses = {
        "total": total,
        "pred": loss_pred,
        "feat": loss_feat,
        "corr": loss_corr,
        "reward_raw": loss_reward,
        "continue_raw": loss_continue,
        "value_raw": loss_value,
        "reward_norm": reward_norm,
        "continue_norm": continue_norm,
        "value_norm": value_norm,
        "struct_prior": loss_struct,
        "diversity": loss_div,
        "overlap": loss_overlap,
        "global_entropy": loss_global,
    }
    return losses, {"lambda_struct": lambda_struct}


@torch.no_grad()
def _rollout_feature_error(model: SlotMemoryWorldModel, batch: dict, device: torch.device, cfg: dict, horizon: int) -> torch.Tensor:
    features = batch["features"].to(device, non_blocking=True)
    actions = batch["actions"].to(device, non_blocking=True)
    b, s, _, _ = features.shape
    horizon = min(int(horizon), s - 1)
    initial_len = s - horizon
    if initial_len < 2:
        return torch.tensor(float("nan"), device=device)
    adapted = model.adapter(features[:, :initial_len])
    slots, global_slots = model.initial_memory(b, device)
    if initial_len > 1:
        slots, global_slots, _, _ = model.warm_start_memory(adapted[:, : initial_len - 1], slots, global_slots)
    current = adapted[:, initial_len - 1]
    errors = []
    for step in range(horizon):
        action_index = initial_len - 1 + step
        out = model.predict_step(current, slots, global_slots, actions[:, action_index])
        pred = out["pred_next_features"]
        target = model.target_next_features(features[:, initial_len + step])
        errors.append(cosine_feature_loss(pred, target))
        slots, global_slots, _, _ = model.update_memory(pred, slots, global_slots)
        current = pred
    return torch.stack(errors).mean()


def _open_loop_feature_loss(model: SlotMemoryWorldModel, features: torch.Tensor, actions: torch.Tensor, horizon: int, prefix_len: int) -> torch.Tensor:
    b = features.shape[0]
    adapted = model.adapter(features[:, :prefix_len])
    slots, global_slots = model.initial_memory(b, features.device)
    if prefix_len > 1:
        slots, global_slots, _, _ = model.warm_start_memory(adapted[:, : prefix_len - 1], slots, global_slots)
    current = adapted[:, prefix_len - 1]
    loss = torch.zeros((), device=features.device, dtype=features.dtype)
    for step in range(horizon):
        action_index = prefix_len - 1 + step
        out = model.predict_step(current, slots, global_slots, actions[:, action_index])
        pred = out["pred_next_features"]
        target = model.target_next_features(features[:, prefix_len + step])
        loss = loss + cosine_feature_loss(pred, target)
        slots, global_slots, _, _ = model.update_memory(pred, slots, global_slots)
        current = pred
    return loss / horizon


@torch.no_grad()
def _evaluate(model: SlotMemoryWorldModel, loader, rollout_loader, device: torch.device, cfg: dict, twohot, loss_ema: dict[str, float]) -> dict[str, float]:
    model.eval()
    max_batches = int(cfg.get("eval", {}).get("max_batches", 4))
    train_max_horizon = max([1] + list(_multistep_feature_weights(cfg).keys()))
    totals = {k: 0.0 for k in ("feat", "corr", "reward_raw", "continue_raw", "value_raw", "struct_prior", "diversity", "overlap", "global_entropy")}
    count = 0
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        features = batch["features"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        rewards = batch["rewards"].to(device, non_blocking=True)
        dones = batch["dones"].to(device, non_blocking=True)
        prefix_len = features.shape[1] - train_max_horizon
        one_features = features[:, : prefix_len + 1]
        one_actions = actions[:, :prefix_len]
        one_rewards = rewards[:, :prefix_len]
        one_dones = dones[:, :prefix_len]
        with _amp_context(device, cfg):
            outputs = model(one_features, one_actions, rewards=one_rewards, dones=one_dones, progress=1.0)
            losses, _ = _loss_bundle(model, outputs, one_features, one_rewards, one_dones, cfg, twohot, loss_ema, 1.0, False)
        for key in totals:
            totals[key] += float(losses[key].detach().cpu())
        count += 1
    metrics = {
        "val_feature": totals["feat"] / max(1, count),
        "val_corr": totals["corr"] / max(1, count),
        "val_reward": totals["reward_raw"] / max(1, count),
        "val_continue": totals["continue_raw"] / max(1, count),
        "val_value": totals["value_raw"] / max(1, count),
        "val_struct_prior": totals["struct_prior"] / max(1, count),
        "val_diversity": totals["diversity"] / max(1, count),
        "val_overlap": totals["overlap"] / max(1, count),
        "val_global_entropy": totals["global_entropy"] / max(1, count),
    }
    try:
        rollout_batch = next(iter(rollout_loader))
    except StopIteration:
        rollout_batch = None
    if rollout_batch is not None:
        rollout_batch_size = int(cfg.get("eval", {}).get("rollout_batch_size", 0))
        if rollout_batch_size > 0:
            rollout_batch = {k: v[:rollout_batch_size] if torch.is_tensor(v) else v for k, v in rollout_batch.items()}
        for horizon in cfg.get("eval", {}).get("rollout_horizons", [1, 5, 10]):
            metrics[f"rollout_{horizon}"] = float(_rollout_feature_error(model, rollout_batch, device, cfg, int(horizon)).detach().cpu())
    model.train()
    return metrics


def train(cfg: dict, config_path: str | Path, max_updates_override: int | None = None, run_dir_override: str | Path | None = None, resume: bool = False) -> Path:
    seed_everything(int(cfg.get("seed", 1)))
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = str(cfg.get("run_name", Path(config_path).stem)).replace("/", "_")
    out_dir = Path(run_dir_override) if run_dir_override else Path(cfg.get("output_dir", "outputs/slot_final")) / f"{run_name}-{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(out_dir, level=cfg.get("log_level", "INFO"))
    log = get_logger(__name__)
    save_config(cfg, out_dir / "config.yaml")
    if config_path:
        shutil.copyfile(config_path, out_dir / "source_config.yaml")
    device = _device(cfg.get("device", "cuda:0"))
    dataset = _build_dataset(cfg)
    train_idx, val_idx = _split_dataset_indices(dataset, cfg)
    train_horizons = _multistep_feature_weights(cfg)
    train_window = _model_feature_window(cfg, rollout_horizon=max([1] + list(train_horizons.keys())))
    rollout_window = _model_feature_window(cfg, rollout_horizon=max([1] + [int(h) for h in cfg.get("eval", {}).get("rollout_horizons", [1, 5, 10])]))
    train_dataset = Subset(dataset.with_feature_window(train_window), train_idx)
    val_dataset = Subset(dataset.with_feature_window(train_window), val_idx)
    rollout_dataset = Subset(dataset.with_feature_window(rollout_window), val_idx)
    loader = _make_loader(train_dataset, cfg, shuffle=True)
    val_loader = _make_loader(val_dataset, cfg, shuffle=False, batch_size=int(cfg.get("eval", {}).get("batch_size", cfg["data"]["batch_size"])))
    rollout_loader = _make_loader(rollout_dataset, cfg, shuffle=False, batch_size=int(cfg.get("eval", {}).get("batch_size", cfg["data"]["batch_size"])))
    assert len(loader) > 0, f"dataloader is empty: train_sequences={len(train_dataset)} batch_size={cfg['data']['batch_size']}"
    model = _make_model(cfg, dataset).to(device)
    loss_cfg = cfg["loss"]
    twohot = SymLogTwoHot(int(loss_cfg.get("twohot_bins", 255))) if loss_cfg.get("symlog_twohot", True) else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["optim"]["lr"]), weight_decay=float(cfg["optim"].get("weight_decay", 0.0)))
    loss_ema: dict[str, float] = {}
    last_ema_delta = 0.0
    start_update = 0
    ckpt_path = out_dir / "checkpoint_last.pt"
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        loss_ema = dict(ckpt.get("loss_ema", {}))
        last_ema_delta = float(ckpt.get("last_ema_delta", 0.0))
        start_update = int(ckpt.get("updates", 0))
        log.info("Resumed from %s at update %d", ckpt_path, start_update)
    total_updates = max_updates_override or int(cfg["train"].get("max_updates", 2000))
    warmup = int(cfg["optim"].get("warmup_updates", 0))
    grad_clip = float(cfg["optim"].get("grad_clip_norm", 100.0))
    grad_accum_steps = max(1, int(cfg.get("train", {}).get("grad_accum_steps", 1)))
    log_every = int(cfg["train"].get("log_every", 100))
    eval_every = int(cfg["train"].get("eval_every", 200))
    save_every = int(cfg["train"].get("save_every", 1000))
    data_iter = iter(loader)
    log.info(
        "slot_final setup run=%s env_id=%s train_window_frames=%d rollout_window_frames=%d batch_size=%d "
        "grad_accum_steps=%d effective_batch_size=%d train_sequences=%d val_sequences=%d tokens=%d dynamic_slots=%d global_slots=%d",
        run_name,
        cfg.get("env_id", ""),
        train_window,
        rollout_window,
        int(cfg["data"]["batch_size"]),
        grad_accum_steps,
        int(cfg["data"]["batch_size"]) * grad_accum_steps,
        len(train_dataset),
        len(val_dataset),
        model.total_tokens,
        model.dynamic_slots,
        model.global_slots,
    )
    last_time = time.perf_counter()
    for update in range(start_update, total_updates):
        progress = update / max(1, total_updates - 1)
        lr_mult = cosine_with_warmup(update, total_updates, warmup, float(cfg["optim"].get("min_lr_ratio", 0.1)))
        for group in optimizer.param_groups:
            group["lr"] = float(cfg["optim"]["lr"]) * lr_mult
        optimizer.zero_grad(set_to_none=True)
        losses = None
        extras = {"lambda_struct": 0.0}
        multistep_losses: dict[int, torch.Tensor] = {}
        train_start = time.perf_counter()
        for _ in range(grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            features = batch["features"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            rewards = batch["rewards"].to(device, non_blocking=True)
            dones = batch["dones"].to(device, non_blocking=True)
            prefix_len = features.shape[1] - max([1] + list(train_horizons.keys()))
            one_features = features[:, : prefix_len + 1]
            one_actions = actions[:, :prefix_len]
            one_rewards = rewards[:, :prefix_len]
            one_dones = dones[:, :prefix_len]
            with _amp_context(device, cfg):
                outputs = model(one_features, one_actions, rewards=one_rewards, dones=one_dones, progress=progress)
                losses, extras = _loss_bundle(model, outputs, one_features, one_rewards, one_dones, cfg, twohot, loss_ema, progress, True)
                loss_total = losses["total"]
                for horizon, weight in train_horizons.items():
                    feature_h = _open_loop_feature_loss(model, features, actions, int(horizon), prefix_len)
                    multistep_losses[int(horizon)] = feature_h
                    loss_total = loss_total + float(weight) * feature_h
            losses["total"] = loss_total
            assert torch.isfinite(loss_total), f"non-finite loss at update {update}: {loss_total}"
            (loss_total / grad_accum_steps).backward()
        assert losses is not None
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        last_ema_delta = model.update_target()
        completed = update + 1
        do_eval = eval_every > 0 and (completed % eval_every == 0 or completed == total_updates)
        val_metrics = _evaluate(model, val_loader, rollout_loader, device, cfg, twohot, loss_ema) if do_eval else {}
        if completed % log_every == 0 or do_eval or completed == total_updates:
            now = time.perf_counter()
            speed = log_every / max(1e-6, now - last_time) if completed % log_every == 0 else 0.0
            if completed % log_every == 0:
                last_time = now
            gpu_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            multistep_extra = " ".join(f"loss/feature_{h}step={float(v.detach().cpu()):.4f}" for h, v in sorted(multistep_losses.items()))
            val_extra = " ".join(f"{k}={v:.4f}" for k, v in sorted(val_metrics.items()))
            log.info(
                "update=%d/%d run=%s env_id=%s loss/total=%.4f loss/feat=%.4f loss/corr=%.4f "
                "loss/reward_raw=%.4f loss/continue_raw=%.4f loss/value_raw=%.4f "
                "loss/reward_norm=%.4f loss/continue_norm=%.4f loss/value_norm=%.4f "
                "loss/struct_prior=%.4f loss/lambda_struct=%.4f loss/diversity=%.4f "
                "loss/overlap=%.4f loss/global_entropy=%.4f memory/total_tokens=%d "
                "memory/dynamic_slots=%d memory/global_slots=%d speed/updates_per_sec=%.4f "
                "gpu/max_memory_allocated_gb=%.4f ema_delta=%.6f %s %s",
                completed,
                total_updates,
                run_name,
                cfg.get("env_id", ""),
                float(losses["total"].detach().cpu()),
                float(losses["feat"].detach().cpu()),
                float(losses["corr"].detach().cpu()),
                float(losses["reward_raw"].detach().cpu()),
                float(losses["continue_raw"].detach().cpu()),
                float(losses["value_raw"].detach().cpu()),
                float(losses["reward_norm"].detach().cpu()),
                float(losses["continue_norm"].detach().cpu()),
                float(losses["value_norm"].detach().cpu()),
                float(losses["struct_prior"].detach().cpu()),
                float(extras["lambda_struct"]),
                float(losses["diversity"].detach().cpu()),
                float(losses["overlap"].detach().cpu()),
                float(losses["global_entropy"].detach().cpu()),
                model.total_tokens,
                model.dynamic_slots,
                model.global_slots,
                speed,
                gpu_gb,
                last_ema_delta,
                multistep_extra,
                val_extra,
            )
        if save_every > 0 and completed % save_every == 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "updates": completed, "loss_ema": loss_ema, "last_ema_delta": last_ema_delta, "cfg": cfg}, ckpt_path)
            log.info("Saved checkpoint to %s", ckpt_path)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "updates": total_updates, "loss_ema": loss_ema, "last_ema_delta": last_ema_delta, "cfg": cfg}, ckpt_path)
    log.info("Saved checkpoint to %s", ckpt_path)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_updates", type=int, default=None)
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--feature_dataset_path", default=None)
    parser.add_argument("--raw_dataset_path", default=None)
    parser.add_argument("--env_id", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--rollout_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--synthetic_if_missing", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.feature_dataset_path is not None:
        cfg.setdefault("data", {})["feature_dataset_path"] = args.feature_dataset_path
    if args.raw_dataset_path is not None:
        cfg.setdefault("data", {})["raw_dataset_path"] = args.raw_dataset_path
    if args.env_id is not None:
        cfg["env_id"] = args.env_id
    if args.batch_size is not None:
        cfg.setdefault("data", {})["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg.setdefault("data", {})["num_workers"] = args.num_workers
    if args.log_every is not None:
        cfg.setdefault("train", {})["log_every"] = args.log_every
    if args.eval_every is not None:
        cfg.setdefault("train", {})["eval_every"] = args.eval_every
    if args.save_every is not None:
        cfg.setdefault("train", {})["save_every"] = args.save_every
    if args.eval_max_batches is not None:
        cfg.setdefault("eval", {})["max_batches"] = args.eval_max_batches
    if args.rollout_batch_size is not None:
        cfg.setdefault("eval", {})["rollout_batch_size"] = args.rollout_batch_size
    if args.grad_accum_steps is not None:
        cfg.setdefault("train", {})["grad_accum_steps"] = args.grad_accum_steps
    if args.synthetic_if_missing:
        cfg.setdefault("data", {})["synthetic_if_missing"] = True
    out = train(cfg, args.config, max_updates_override=args.max_updates, run_dir_override=args.run_dir, resume=args.resume)
    print(f"Run complete: {out}")


if __name__ == "__main__":
    main()
