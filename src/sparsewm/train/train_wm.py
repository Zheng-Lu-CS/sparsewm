from __future__ import annotations

import argparse
import contextlib
import math
import os
import signal
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from sparsewm.data.sequence_dataset import CachedFeatureSequenceDataset, make_synthetic_feature_cache
from sparsewm.losses.feature_losses import cosine_feature_loss, local_correspondence_loss
from sparsewm.losses.rl_losses import continuation_loss
from sparsewm.losses.symlog_twohot import SymLogTwoHot
from sparsewm.models.sparsewm_agent import SparseWMModel
from sparsewm.utils.config import load_config, save_config
from sparsewm.utils.logging import configure_logging, get_logger
from sparsewm.utils.schedules import cosine_with_warmup
from sparsewm.utils.seed import seed_everything
from sparsewm.utils.visualization import save_selection_npz


_RAW_FRAME_CACHE: dict[str, object] = {}


def _init_distributed() -> dict[str, int | bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    enabled = world_size > 1
    if enabled and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    return {"enabled": enabled, "world_size": world_size, "rank": rank, "local_rank": local_rank}


def _is_rank0(dist_state: dict[str, int | bool]) -> bool:
    return int(dist_state["rank"]) == 0


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def _device_for_process(cfg: dict, dist_state: dict[str, int | bool]) -> torch.device:
    if dist_state["enabled"]:
        if torch.cuda.is_available():
            local_rank = int(dist_state["local_rank"])
            torch.cuda.set_device(local_rank)
            return torch.device("cuda", local_rank)
        return torch.device("cpu")
    return _device(cfg.get("device", "cuda:0"))


def _unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def _model_feature_window(cfg: dict, rollout_horizon: int = 1) -> int:
    history = int(cfg.get("memory", {}).get("history_length", 8))
    horizon = max(1, int(rollout_horizon))
    return history + horizon + 1


def _multistep_feature_weights(cfg: dict) -> dict[int, float]:
    raw = cfg.get("loss", {}).get("multistep_feature_weights", {})
    return {int(k): float(v) for k, v in raw.items() if int(k) > 1 and float(v) != 0.0}


def _build_dataset(cfg: dict) -> CachedFeatureSequenceDataset:
    data_cfg = cfg["data"]
    path = Path(data_cfg["feature_dataset_path"])
    if not path.exists():
        if not data_cfg.get("synthetic_if_missing", False):
            raise FileNotFoundError(f"feature cache missing: {path}")
        patch_downsample = cfg.get("dino", {}).get("patch_downsample", 2)
        side = 224 // 14
        if patch_downsample:
            side //= int(patch_downsample)
        make_synthetic_feature_cache(
            path,
            num_steps=int(data_cfg.get("synthetic_num_steps", 128)),
            num_patches=side * side,
            dino_dim=int(data_cfg.get("synthetic_dino_dim", 384)),
            num_actions=int(data_cfg.get("synthetic_num_actions", 6)),
            seed=int(cfg.get("seed", 1)),
        )
    return CachedFeatureSequenceDataset(path, sequence_length=int(data_cfg["sequence_length"]))


def _split_dataset_indices(dataset: CachedFeatureSequenceDataset, cfg: dict) -> tuple[list[int], list[int]]:
    data_cfg = cfg["data"]
    split_seed = int(data_cfg.get("split_seed", cfg.get("seed", 1)))
    train_fraction = float(data_cfg.get("train_fraction", 0.8))
    n = len(dataset)
    gen = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=gen).tolist()
    n_train = max(1, min(n - 1, int(round(n * train_fraction)))) if n > 1 else n
    train_idx = perm[:n_train]
    val_idx = perm[n_train:] if n > 1 else perm
    if not val_idx:
        val_idx = train_idx[-1:]
    return train_idx, val_idx


def _split_dataset(dataset: CachedFeatureSequenceDataset, cfg: dict) -> tuple[Subset, Subset]:
    train_idx, val_idx = _split_dataset_indices(dataset, cfg)
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def _make_loader(
    dataset,
    cfg: dict,
    shuffle: bool,
    batch_size: int | None = None,
    sampler: DistributedSampler | None = None,
    drop_last: bool | None = None,
) -> DataLoader:
    data_cfg = cfg["data"]
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(batch_size or data_cfg["batch_size"])
    # For formal runs with enough data we drop incomplete train batches. For smoke
    # or accidentally small caches, keeping the final batch gives a clear run and
    # avoids DataLoader length becoming zero.
    if drop_last is None:
        drop_last = bool(shuffle and len(dataset) >= batch_size)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle and sampler is None,
        "sampler": sampler,
        "num_workers": num_workers,
        "drop_last": drop_last,
        "pin_memory": bool(data_cfg.get("pin_memory", False)),
        "persistent_workers": bool(data_cfg.get("persistent_workers", False)) and num_workers > 0,
    }
    if num_workers > 0 and data_cfg.get("prefetch_factor") is not None:
        kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor"))
    return DataLoader(dataset, **kwargs)


def _make_model(cfg: dict, dataset: CachedFeatureSequenceDataset) -> SparseWMModel:
    _, num_patches, dino_dim = dataset.features.shape
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    selector_cfg = cfg["selector"]
    selector_kwargs = {
        "score_ema_tau": selector_cfg.get("score_ema_tau", 0.95),
        "diversity_radius": selector_cfg.get("diversity_radius", 1),
        "local_matching_radius": selector_cfg.get("local_matching_radius", 1),
        "quotas": selector_cfg.get("quotas"),
        "stage1_until": selector_cfg.get("schedule", {}).get("stage1_until", 0.20),
        "stage2_until": selector_cfg.get("schedule", {}).get("stage2_until", 0.40),
        "stage3_until": selector_cfg.get("schedule", {}).get("stage3_until", 0.70),
        "enabled": selector_cfg.get("enabled"),
        "fast_topk": selector_cfg.get("fast_topk", True),
    }
    return SparseWMModel(
        dino_dim=dino_dim,
        num_patches=num_patches,
        num_actions=int(dataset.data.get("num_actions", cfg.get("num_actions", 6))),
        d_model=int(model_cfg["d_model"]),
        adapter_hidden=int(cfg["adapter"]["hidden_dim"]),
        adapter_alpha_init=float(cfg["adapter"]["alpha_init"]),
        target_ema_tau=float(cfg["adapter"]["target_ema_tau"]),
        history_length=int(cfg["memory"]["history_length"]),
        sparse_k=int(cfg["memory"]["sparse_k"]),
        transformer_depth=int(model_cfg["transformer_depth"]),
        transformer_heads=int(model_cfg["transformer_heads"]),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
        norm=model_cfg.get("norm", "rmsnorm"),
        reward_output_dim=int(loss_cfg.get("twohot_bins", 255)) if loss_cfg.get("symlog_twohot", True) else 1,
        value_output_dim=int(loss_cfg.get("twohot_bins", 255)) if loss_cfg.get("symlog_twohot", True) else 1,
        selector_kwargs=selector_kwargs,
        memory_mode=cfg["memory"].get("mode", "sparse_history"),
    )


def _scalar_or_twohot_loss(logits: torch.Tensor, target: torch.Tensor, twohot: SymLogTwoHot | None) -> torch.Tensor:
    if twohot is None:
        return F.mse_loss(logits.squeeze(-1), target)
    return twohot.loss(logits, target)


def _amp_context(device: torch.device, cfg: dict):
    amp_mode = str(cfg.get("optim", {}).get("amp", cfg.get("train", {}).get("use_amp", "false"))).lower()
    enabled = device.type == "cuda" and amp_mode in {"bf16", "bfloat16", "true", "1"}
    if not enabled:
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _loss_bundle(model: SparseWMModel, outputs: dict, features: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, cfg: dict, twohot: SymLogTwoHot | None) -> dict[str, torch.Tensor]:
    loss_cfg = cfg["loss"]
    raw_model = _unwrap_model(model)
    with torch.no_grad():
        target_next = raw_model.target_next_features(features[:, -1])
    loss_feature = cosine_feature_loss(outputs["pred_next_features"], target_next)
    loss_corr = local_correspondence_loss(
        outputs["pred_next_features"],
        target_next,
        radius=int(loss_cfg.get("local_corr_radius", 1)),
        lambda_pos=float(loss_cfg.get("local_corr_lambda_pos", 0.05)),
    )
    current_reward = rewards[:, -1]
    current_done = dones[:, -1]
    loss_reward = _scalar_or_twohot_loss(outputs["reward"], current_reward, twohot)
    loss_continue = continuation_loss(outputs["continue"], current_done)
    value_target = rewards.flip(1).cumsum(dim=1).flip(1)[:, -1]
    loss_value = _scalar_or_twohot_loss(outputs["value"], value_target, twohot)
    loss_total = (
        float(loss_cfg.get("feature_weight", 1.0)) * loss_feature
        + float(loss_cfg.get("corr_feature_weight", 0.2)) * loss_corr
        + float(loss_cfg.get("reward_weight", 1.0)) * loss_reward
        + float(loss_cfg.get("continue_weight", 1.0)) * loss_continue
        + float(loss_cfg.get("value_weight", 0.5)) * loss_value
    )
    if "policy" in outputs:
        # Stage A-clean does not train a policy target, but the policy head is
        # still part of the model output for saliency/readout plumbing. Touch it
        # with a zero-weight term so DDP sees the parameters in the autograd
        # graph without changing the objective.
        loss_total = loss_total + outputs["policy"].sum() * 0.0
    return {
        "total": loss_total,
        "feature": loss_feature,
        "corr": loss_corr,
        "reward": loss_reward,
        "continue": loss_continue,
        "value": loss_value,
    }


@torch.no_grad()
def _rollout_feature_error(model: SparseWMModel, batch: dict, device: torch.device, cfg: dict, horizon: int) -> torch.Tensor:
    raw_model = _unwrap_model(model)
    features = batch["features"].to(device, non_blocking=True)
    actions = batch["actions"].to(device, non_blocking=True)
    dones = batch["dones"].to(device, non_blocking=True)
    b, s, _, _ = features.shape
    assert actions.shape[1] == s - 1
    if horizon >= s:
        horizon = s - 1
    initial_len = s - horizon
    if initial_len < 1:
        return torch.tensor(float("nan"), device=device)
    adapted_context = raw_model.adapter(features[:, :initial_len])
    errors = []
    for step in range(horizon):
        action_prefix = actions[:, : initial_len + step]
        done_prefix = dones[:, : initial_len + step]
        out = raw_model.forward_adapted(adapted_context, action_prefix, dones=done_prefix, progress=1.0)
        pred = out["pred_next_features"]
        target_index = initial_len + step
        target = raw_model.target_next_features(features[:, target_index])
        errors.append(cosine_feature_loss(pred, target))
        adapted_context = torch.cat([adapted_context, pred.unsqueeze(1)], dim=1)
    return torch.stack(errors).mean()


@torch.no_grad()
def _rollout_feature_error_fixed_indices(model: SparseWMModel, batch: dict, device: torch.device, cfg: dict, horizon: int) -> torch.Tensor:
    raw_model = _unwrap_model(model)
    features = batch["features"].to(device, non_blocking=True)
    actions = batch["actions"].to(device, non_blocking=True)
    dones = batch["dones"].to(device, non_blocking=True)
    b, s, n, _ = features.shape
    assert actions.shape[1] == s - 1
    if horizon >= s:
        horizon = s - 1
    initial_len = s - horizon
    history = int(cfg.get("memory", {}).get("history_length", 8))
    if initial_len < history + 1:
        return torch.tensor(float("nan"), device=device)

    # The rollout start is the only point where true historical features are
    # allowed to run through the selector. Future memory is then built by
    # pushing predicted dense frames and reusing the fixed start-frame indices.
    initial_adapted = raw_model.adapter(features[:, :initial_len])
    initial_actions = actions[:, :initial_len]
    initial_dones = dones[:, :initial_len]
    initial_out = raw_model.forward_adapted(initial_adapted, initial_actions, dones=initial_dones, progress=1.0)
    pred = initial_out["pred_next_features"]
    errors = [cosine_feature_loss(pred, raw_model.target_next_features(features[:, initial_len]))]
    if horizon == 1:
        return torch.stack(errors).mean()

    initial_selector = initial_out["selector"]
    bank_context = torch.cat([initial_adapted[:, initial_len - history : initial_len], pred.unsqueeze(1)], dim=1)
    if initial_selector.selected_indices.shape[-1] > 0:
        hist_indices = initial_selector.selected_indices[:, initial_len - history : initial_len]
        hist_types = initial_selector.selected_types[:, initial_len - history : initial_len]
        hist_scores = initial_selector.selected_scores[:, initial_len - history : initial_len]
        fixed_indices = initial_selector.selected_indices[:, initial_len - 1 : initial_len].clone()
        fixed_types = initial_selector.selected_types[:, initial_len - 1 : initial_len].clone()
        fixed_scores = initial_selector.selected_scores[:, initial_len - 1 : initial_len].clone()
        bank_indices = torch.cat([hist_indices, fixed_indices], dim=1)
        bank_types = torch.cat([hist_types, fixed_types], dim=1)
        bank_scores = torch.cat([hist_scores, fixed_scores], dim=1)
    else:
        fixed_indices = torch.empty(b, 1, 0, dtype=torch.long, device=device)
        fixed_types = fixed_indices.clone()
        fixed_scores = torch.empty(b, 1, 0, dtype=initial_adapted.dtype, device=device)
        bank_indices = torch.empty(b, history + 1, 0, dtype=torch.long, device=device)
        bank_types = bank_indices.clone()
        bank_scores = torch.empty(b, history + 1, 0, dtype=initial_adapted.dtype, device=device)

    for step in range(1, horizon):
        current_action_index = initial_len - 1 + step
        action_start = current_action_index - history
        synthetic_actions = actions[:, action_start : current_action_index + 1]
        synthetic_dones = dones[:, action_start : current_action_index + 1]
        assert synthetic_actions.shape[1] == history + 1
        memory_out = raw_model.memory(
            bank_context,
            bank_indices,
            bank_types,
            bank_scores,
            actions=synthetic_actions,
            current_t=history,
        )
        assert max(memory_out.metadata["used_feature_indices"], default=history) <= history
        hidden = raw_model.transformer(memory_out.tokens)
        current_slice = memory_out.metadata["current_token_slice"]
        assert current_slice is not None, "current dense tokens are required for fixed-indices rollout"
        pred = raw_model.heads["feature"](hidden[:, current_slice, :])
        errors.append(cosine_feature_loss(pred, raw_model.target_next_features(features[:, initial_len + step])))
        bank_context = torch.cat([bank_context[:, 1:], pred.unsqueeze(1)], dim=1)
        bank_indices = torch.cat([bank_indices[:, 1:], fixed_indices], dim=1)
        bank_types = torch.cat([bank_types[:, 1:], fixed_types], dim=1)
        bank_scores = torch.cat([bank_scores[:, 1:], fixed_scores], dim=1)
    return torch.stack(errors).mean()


def _open_loop_feature_loss(
    model: SparseWMModel,
    features: torch.Tensor,
    actions: torch.Tensor,
    dones: torch.Tensor,
    horizon: int,
    prefix_len: int,
) -> torch.Tensor:
    raw_model = _unwrap_model(model)
    s = features.shape[1]
    horizon = int(horizon)
    if horizon < 1 or prefix_len + horizon > s:
        return torch.tensor(float("nan"), device=features.device)
    adapted_context = raw_model.adapter(features[:, :prefix_len])
    loss = torch.zeros((), device=features.device, dtype=features.dtype)
    for step in range(horizon):
        action_prefix = actions[:, : prefix_len + step]
        done_prefix = dones[:, : prefix_len + step]
        out = raw_model.forward_adapted(adapted_context, action_prefix, dones=done_prefix, progress=1.0)
        pred = out["pred_next_features"]
        with torch.no_grad():
            target = raw_model.target_next_features(features[:, prefix_len + step])
        loss = loss + cosine_feature_loss(pred, target)
        adapted_context = torch.cat([adapted_context, pred.unsqueeze(1)], dim=1)
    return loss / horizon


def _read_raw_frames(raw_path: str | Path | None):
    if raw_path is None:
        return None
    path = Path(raw_path)
    if not path.exists():
        return None
    cache_key = str(path.resolve())
    if cache_key in _RAW_FRAME_CACHE:
        return _RAW_FRAME_CACHE[cache_key]
    data = torch.load(path, map_location="cpu", weights_only=False)
    frames = data.get("observations", data.get("frames"))
    _RAW_FRAME_CACHE[cache_key] = frames
    return frames


def _save_visualizations(out_dir: Path, batch: dict, outputs: dict, cfg: dict, update: int) -> None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    vis_cfg = cfg.get("visualization", {})
    if not vis_cfg.get("enabled", True):
        return
    max_images = int(vis_cfg.get("max_images", 16))
    vis_dir = out_dir / "vis" / f"update_{update:06d}"
    vis_dir.mkdir(parents=True, exist_ok=True)
    selector = outputs["selector"]
    indices = selector.selected_indices.detach().cpu()
    types = selector.selected_types.detach().cpu()
    scores = selector.selected_scores.detach().float().cpu()
    save_selection_npz(vis_dir / "selected_patches.npz", indices.numpy(), types.numpy(), scores.numpy())
    raw_frames = _read_raw_frames(cfg.get("data", {}).get("raw_dataset_path"))
    starts = batch["start"].detach().cpu().tolist()
    seq_len = int(cfg["data"]["sequence_length"])
    n = int(outputs["pred_next_features"].shape[1])
    grid = int(math.sqrt(n))
    colors = {
        1: (80, 160, 255),
        2: (255, 80, 80),
        3: (255, 180, 60),
        4: (120, 220, 120),
        5: (220, 120, 220),
        6: (255, 255, 80),
    }
    mode = outputs["memory"].get("memory_mode", "sparse_history")
    for bi, start in enumerate(starts[:max_images]):
        frame_index = int(start) + seq_len - 1
        if raw_frames is not None and frame_index < len(raw_frames):
            arr = raw_frames[frame_index].numpy() if hasattr(raw_frames[frame_index], "numpy") else np.asarray(raw_frames[frame_index])
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = np.moveaxis(arr, 0, -1)
            arr = arr.astype(np.uint8)
            img = Image.fromarray(arr).convert("RGB").resize((224, 224))
        else:
            img = Image.new("RGB", (224, 224), color=(20, 20, 20))
        draw = ImageDraw.Draw(img, "RGBA")
        if mode == "full_history":
            chosen = list(range(n))
            chosen_types = [1] * n
        else:
            chosen = indices[bi, -1].tolist() if indices.numel() else []
            chosen_types = types[bi, -1].tolist() if types.numel() else []
        cell = 224 / max(1, grid)
        for idx, typ in zip(chosen, chosen_types):
            if idx < 0 or idx >= n:
                continue
            y, x = divmod(int(idx), grid)
            color = colors.get(int(typ), (200, 200, 200))
            draw.rectangle([x * cell, y * cell, (x + 1) * cell, (y + 1) * cell], outline=color + (230,), width=2)
        draw.text((4, 4), f"{mode} update={update}", fill=(255, 255, 255))
        img.save(vis_dir / f"sample_{bi:02d}.png")


@torch.no_grad()
def _evaluate(
    model: SparseWMModel,
    loader: DataLoader,
    rollout_loader: DataLoader,
    device: torch.device,
    cfg: dict,
    twohot: SymLogTwoHot | None,
    out_dir: Path,
    update: int,
) -> dict[str, float]:
    model.eval()
    max_batches = int(cfg.get("eval", {}).get("max_batches", 4))
    totals: dict[str, float] = {k: 0.0 for k in ("feature", "corr", "reward", "continue", "value")}
    count = 0
    first_batch = None
    first_outputs = None
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= max_batches:
                break
            features = batch["features"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            rewards = batch["rewards"].to(device, non_blocking=True)
            dones = batch["dones"].to(device, non_blocking=True)
            with _amp_context(device, cfg):
                outputs = model(features, actions, rewards=rewards, dones=dones, progress=1.0)
                losses = _loss_bundle(model, outputs, features, rewards, dones, cfg, twohot)
            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            count += 1
            if first_batch is None:
                first_batch = batch
                first_outputs = outputs
    metrics = {f"val/loss_{k}": v / max(1, count) for k, v in totals.items()}
    rollout_batch = None
    try:
        rollout_batch = next(iter(rollout_loader))
    except StopIteration:
        rollout_batch = first_batch
    if rollout_batch is not None:
        rollout_batch_size = int(cfg.get("eval", {}).get("rollout_batch_size", 0))
        if rollout_batch_size > 0:
            rollout_batch = {
                key: value[:rollout_batch_size] if torch.is_tensor(value) and value.shape[0] > rollout_batch_size else value
                for key, value in rollout_batch.items()
            }
        rollout_mode = str(cfg.get("eval", {}).get("rollout_mode", "autoregressive"))
        for horizon in cfg.get("eval", {}).get("rollout_horizons", [1, 5, 10]):
            if rollout_mode == "fixed_indices":
                err = _rollout_feature_error_fixed_indices(model, rollout_batch, device, cfg, int(horizon))
            else:
                err = _rollout_feature_error(model, rollout_batch, device, cfg, int(horizon))
            metrics[f"val/rollout_feature_{horizon}"] = float(err.detach().cpu())
    if first_batch is not None and first_outputs is not None:
        _save_visualizations(out_dir, first_batch, first_outputs, cfg, update)
    model.train()
    return metrics


def train(
    cfg: dict,
    config_path: str | Path,
    max_updates_override: int | None = None,
    run_dir_override: str | Path | None = None,
    resume: bool = False,
) -> Path:
    dist_state = _init_distributed()
    rank0 = _is_rank0(dist_state)
    rank = int(dist_state["rank"])
    world_size = int(dist_state["world_size"])
    seed_everything(int(cfg.get("seed", 1)) + rank)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    config_stem = Path(config_path).stem if config_path else str(cfg.get("run_name", "wm"))
    run_name = str(cfg.get("run_name", config_stem)).replace("/", "_").replace("\\", "_")
    if run_dir_override is not None:
        out_dir = Path(run_dir_override)
    elif cfg.get("exact_output_dir"):
        out_dir = Path(cfg.get("output_dir", "outputs")) / run_name
    else:
        out_dir = Path(cfg.get("output_dir", "outputs")) / f"{run_name}-{timestamp}"
    if rank0:
        out_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(out_dir if rank0 else None, level=cfg.get("log_level", "INFO") if rank0 else "ERROR")
    log = get_logger(__name__)
    if rank0:
        save_config(cfg, out_dir / "config.yaml")
    if rank0 and config_path:
        shutil.copyfile(config_path, out_dir / "source_config.yaml")
    if dist_state["enabled"]:
        dist.barrier()
    device = _device_for_process(cfg, dist_state)
    dataset = _build_dataset(cfg)
    train_idx, val_idx = _split_dataset_indices(dataset, cfg)
    train_multistep_weights = _multistep_feature_weights(cfg)
    train_max_horizon = max([1, *train_multistep_weights.keys()])
    train_window = _model_feature_window(cfg, rollout_horizon=train_max_horizon)
    rollout_horizons = [int(h) for h in cfg.get("eval", {}).get("rollout_horizons", [1, 5, 10])]
    rollout_window = _model_feature_window(cfg, rollout_horizon=max(rollout_horizons or [1]))
    train_dataset = Subset(dataset.with_feature_window(train_window), train_idx)
    val_dataset = Subset(dataset.with_feature_window(train_window), val_idx)
    rollout_val_dataset = Subset(dataset.with_feature_window(rollout_window), val_idx)
    train_batch_size = int(cfg["data"]["batch_size"])
    if dist_state["enabled"] and bool(cfg.get("train", {}).get("ddp_global_batch_size", True)):
        if train_batch_size % world_size != 0:
            raise ValueError(f"DDP global batch_size={train_batch_size} must be divisible by world_size={world_size}")
        train_batch_size = max(1, train_batch_size // world_size)
    train_drop_last = bool(len(train_dataset) >= train_batch_size)
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=train_drop_last)
        if dist_state["enabled"]
        else None
    )
    loader = _make_loader(
        train_dataset,
        cfg,
        shuffle=train_sampler is None,
        batch_size=train_batch_size,
        sampler=train_sampler,
        drop_last=train_drop_last,
    )
    eval_batch_size = int(cfg.get("eval", {}).get("batch_size", cfg["data"]["batch_size"]))
    val_loader = _make_loader(val_dataset, cfg, shuffle=False, batch_size=eval_batch_size) if rank0 else None
    rollout_loader = _make_loader(rollout_val_dataset, cfg, shuffle=False, batch_size=eval_batch_size) if rank0 else None
    grad_accum_steps = max(1, int(cfg.get("train", {}).get("grad_accum_steps", 1)))
    assert len(loader) > 0, (
        f"dataloader is empty: train_sequences={len(train_dataset)} "
        f"per_rank_batch_size={train_batch_size} global_batch_size={cfg['data']['batch_size']} "
        f"feature_dataset={cfg['data']['feature_dataset_path']}"
    )
    raw_model = _make_model(cfg, dataset).to(device)
    loss_cfg = cfg["loss"]
    twohot = SymLogTwoHot(int(loss_cfg.get("twohot_bins", 255))) if loss_cfg.get("symlog_twohot", True) else None
    last_ema_delta = 0.0
    start_update = 0
    ckpt_path = out_dir / "checkpoint_last.pt"
    ckpt = None
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        start_update = int(ckpt.get("updates", 0))
        last_ema_delta = float(ckpt.get("last_ema_delta", 0.0))
    if dist_state["enabled"]:
        if device.type == "cuda":
            model = DistributedDataParallel(raw_model, device_ids=[device.index], output_device=device.index)
        else:
            model = DistributedDataParallel(raw_model)
    else:
        model = raw_model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optim"]["lr"]),
        weight_decay=float(cfg["optim"].get("weight_decay", 0.0)),
    )
    if ckpt is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if ckpt is not None and rank0:
        log.info("Resumed from %s at update %d", ckpt_path, start_update)
    if rank0:
        log.info(
            "Stage A-clean setup: rank=%d world_size=%d train_window_frames=%d rollout_window_frames=%d "
            "global_batch_size=%d per_rank_batch_size=%d grad_accum_steps=%d effective_batch_size=%d "
            "train_sequences=%d val_sequences=%d train_multistep=%s rollout_mode=%s env_id=%s",
            rank,
            world_size,
            train_window,
            rollout_window,
            int(cfg["data"]["batch_size"]),
            train_batch_size,
            grad_accum_steps,
            int(cfg["data"]["batch_size"]) * grad_accum_steps,
            len(train_dataset),
            len(val_dataset),
            train_multistep_weights,
            cfg.get("eval", {}).get("rollout_mode", "autoregressive"),
            cfg.get("env_id", cfg.get("benchmark", "")),
        )
    updates_per_epoch = int(cfg["train"].get("updates_per_epoch", 1000))
    epochs = int(cfg["train"].get("epochs", 1))
    total_updates = max_updates_override or int(cfg["train"].get("max_updates", epochs * updates_per_epoch))
    total_updates = min(total_updates, epochs * updates_per_epoch)
    warmup = int(cfg["optim"].get("warmup_updates", 0))
    grad_clip = float(cfg["optim"].get("grad_clip_norm", 100.0))
    log_every = int(cfg["train"].get("log_every", 100))
    eval_every = int(cfg["train"].get("eval_every", 0))
    sampler_epoch = start_update // max(1, len(loader))
    if train_sampler is not None:
        train_sampler.set_epoch(sampler_epoch)
    data_iter = iter(loader)
    stop_requested = False
    last_time = time.perf_counter()
    data_time_window = 0.0
    train_time_window = 0.0
    window_updates = 0
    last_eval_sec = 0.0

    def _request_stop(signum, frame):  # noqa: ANN001
        nonlocal stop_requested
        stop_requested = True
        log.warning("Received signal %s; will save checkpoint after the current update.", signum)

    old_sigterm = signal.getsignal(signal.SIGTERM)
    old_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    completed_updates = start_update

    def _save_checkpoint(name: str, updates: int) -> None:
        if not rank0:
            return
        ckpt = {
            "model": _unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": cfg,
            "updates": updates,
            "last_ema_delta": last_ema_delta,
        }
        torch.save(ckpt, out_dir / name)
        log.info("Saved checkpoint to %s", out_dir / name)

    try:
        for update in range(start_update, total_updates):
            train_start = time.perf_counter()
            progress = update / max(1, total_updates - 1)
            lr_mult = cosine_with_warmup(update, total_updates, warmup, float(cfg["optim"].get("min_lr_ratio", 0.1)))
            for group in optimizer.param_groups:
                group["lr"] = float(cfg["optim"]["lr"]) * lr_mult
            optimizer.zero_grad(set_to_none=True)
            multistep_losses: dict[int, torch.Tensor] = {}
            outputs = None
            losses = None
            loss_total = None
            for accum_idx in range(grad_accum_steps):
                fetch_start = time.perf_counter()
                try:
                    batch = next(data_iter)
                except StopIteration:
                    sampler_epoch += 1
                    if train_sampler is not None:
                        train_sampler.set_epoch(sampler_epoch)
                    data_iter = iter(loader)
                    batch = next(data_iter)
                data_time_window += time.perf_counter() - fetch_start
                features = batch["features"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)
                rewards = batch["rewards"].to(device, non_blocking=True)
                dones = batch["dones"].to(device, non_blocking=True)
                prefix_len = features.shape[1] - train_max_horizon
                one_step_features = features[:, : prefix_len + 1]
                one_step_actions = actions[:, :prefix_len]
                one_step_rewards = rewards[:, :prefix_len]
                one_step_dones = dones[:, :prefix_len]
                with _amp_context(device, cfg):
                    outputs = model(one_step_features, one_step_actions, rewards=one_step_rewards, dones=one_step_dones, progress=progress)
                    losses = _loss_bundle(model, outputs, one_step_features, one_step_rewards, one_step_dones, cfg, twohot)
                    loss_total = losses["total"]
                    for horizon, weight in train_multistep_weights.items():
                        feature_loss_h = _open_loop_feature_loss(model, features, actions, dones, horizon=horizon, prefix_len=prefix_len)
                        multistep_losses[horizon] = feature_loss_h
                        loss_total = loss_total + weight * feature_loss_h
                losses["total"] = loss_total
                assert torch.isfinite(loss_total), f"non-finite loss at update {update}: {loss_total}"
                (loss_total / grad_accum_steps).backward()
            assert outputs is not None and losses is not None and loss_total is not None
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            last_ema_delta = _unwrap_model(model).update_target()
            completed_updates = update + 1
            train_time_window += time.perf_counter() - train_start
            window_updates += 1
            if update == 0 and rank0:
                selector = outputs["selector"]
                save_selection_npz(
                    out_dir / "selected_update0000.npz",
                    selector.selected_indices.detach().cpu().numpy(),
                    selector.selected_types.detach().cpu().numpy(),
                    selector.selected_scores.detach().float().cpu().numpy(),
                )
            do_eval = eval_every > 0 and (completed_updates % eval_every == 0 or completed_updates == total_updates)
            val_metrics = {}
            if do_eval:
                eval_start = time.perf_counter()
                if dist_state["enabled"]:
                    dist.barrier()
                if rank0:
                    assert val_loader is not None and rollout_loader is not None
                    val_metrics = _evaluate(
                        _unwrap_model(model),
                        val_loader,
                        rollout_loader,
                        device,
                        cfg,
                        twohot,
                        out_dir,
                        completed_updates,
                    )
                if dist_state["enabled"]:
                    dist.barrier()
                last_eval_sec = time.perf_counter() - eval_start
            if rank0 and (completed_updates % log_every == 0 or completed_updates == total_updates or do_eval):
                mem = outputs["memory"]
                selector_stats = outputs["selector"].stats
                now = time.perf_counter()
                updates_per_sec = log_every / max(1e-6, now - last_time) if completed_updates % log_every == 0 else 0.0
                data_sec = data_time_window / max(1, window_updates)
                train_sec = train_time_window / max(1, window_updates)
                if completed_updates % log_every == 0:
                    last_time = now
                    data_time_window = 0.0
                    train_time_window = 0.0
                    window_updates = 0
                gpu_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                train_extra = " ".join(
                    f"train/loss_feature_{horizon}step={float(loss.detach().cpu()):.4f}"
                    for horizon, loss in sorted(multistep_losses.items())
                )
                extra = " ".join(item for item in [train_extra, " ".join(f"{k}={v:.4f}" for k, v in sorted(val_metrics.items()))] if item)
                log.info(
                    "perf update=%d/%d speed/updates_per_sec=%.4f speed/data_sec_per_update=%.4f "
                    "speed/train_sec_per_update=%.4f speed/eval_sec_last=%.4f "
                    "gpu/max_memory_allocated_gb=%.4f global_batch_size=%d per_rank_batch_size=%d "
                    "grad_accum_steps=%d effective_batch_size=%d world_size=%d rollout/mode=%s",
                    update + 1,
                    total_updates,
                    updates_per_sec,
                    data_sec,
                    train_sec,
                    last_eval_sec,
                    gpu_gb,
                    int(cfg["data"]["batch_size"]),
                    train_batch_size,
                    grad_accum_steps,
                    int(cfg["data"]["batch_size"]) * grad_accum_steps,
                    world_size,
                    cfg.get("eval", {}).get("rollout_mode", "autoregressive"),
                )
                log.info(
                    "update=%d/%d train/loss_total=%.4f train/loss_feature=%.4f train/loss_corr=%.4f "
                    "train/loss_reward=%.4f train/loss_continue=%.4f train/loss_value=%.4f "
                    "selector/k_structural=%.1f selector/k_random=%.1f selector/k_uncertainty=%.1f "
                    "selector/k_value=%.1f selector/k_policy=%.1f memory/mode=%s memory/total_tokens=%s "
                    "memory/token_reduction_vs_full_history=%.4f adapter/alpha=%.4f ema_delta=%.6f "
                    "speed/updates_per_sec=%.4f speed/data_sec_per_update=%.4f "
                    "speed/train_sec_per_update=%.4f speed/eval_sec_last=%.4f "
                    "gpu/max_memory_allocated_gb=%.4f grad_accum_steps=%d effective_batch_size=%d %s",
                    update + 1,
                    total_updates,
                    float(loss_total.detach().cpu()),
                    float(losses["feature"].detach().cpu()),
                    float(losses["corr"].detach().cpu()),
                    float(losses["reward"].detach().cpu()),
                    float(losses["continue"].detach().cpu()),
                    float(losses["value"].detach().cpu()),
                    selector_stats.get("k_structural", math.nan),
                    selector_stats.get("k_random", math.nan),
                    selector_stats.get("k_uncertainty", 0.0),
                    selector_stats.get("k_value", 0.0),
                    selector_stats.get("k_policy", 0.0),
                    mem.get("memory_mode", "sparse_history"),
                    mem["total_tokens"],
                    float(mem.get("token_reduction_vs_full_history", math.nan)),
                    float(_unwrap_model(model).adapter.alpha.detach().cpu()),
                    last_ema_delta,
                    updates_per_sec,
                    data_sec,
                    train_sec,
                    last_eval_sec,
                    gpu_gb,
                    grad_accum_steps,
                    int(cfg["data"]["batch_size"]) * grad_accum_steps,
                    extra,
                )
            if int(cfg["train"].get("save_every", 0)) > 0 and completed_updates % int(cfg["train"].get("save_every", 0)) == 0:
                _save_checkpoint("checkpoint_last.pt", completed_updates)
            if stop_requested:
                break
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.signal(signal.SIGINT, old_sigint)
    _save_checkpoint("checkpoint_last.pt", completed_updates)
    if dist_state["enabled"]:
        dist.destroy_process_group()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_updates", type=int, default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--rollout_batch_size", type=int, default=None)
    parser.add_argument("--vis_max_images", type=int, default=None)
    parser.add_argument("--disable_visualization", action="store_true")
    parser.add_argument("--feature_dataset_path", default=None)
    parser.add_argument("--raw_dataset_path", default=None)
    parser.add_argument("--env_id", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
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
    if args.grad_accum_steps is not None:
        cfg.setdefault("train", {})["grad_accum_steps"] = args.grad_accum_steps
    if args.eval_max_batches is not None:
        cfg.setdefault("eval", {})["max_batches"] = args.eval_max_batches
    if args.rollout_batch_size is not None:
        cfg.setdefault("eval", {})["rollout_batch_size"] = args.rollout_batch_size
    if args.vis_max_images is not None:
        cfg.setdefault("visualization", {})["max_images"] = args.vis_max_images
    if args.disable_visualization:
        cfg.setdefault("visualization", {})["enabled"] = False
    out = train(cfg, args.config, max_updates_override=args.max_updates, run_dir_override=args.run_dir, resume=args.resume)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Run complete: {out}")


if __name__ == "__main__":
    main()
