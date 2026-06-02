from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from sparsewm.losses.feature_losses import cosine_feature_loss, local_correspondence_loss
from sparsewm.losses.rl_losses import continuation_loss
from sparsewm.losses.symlog_twohot import SymLogTwoHot
from sparsewm.train.train_slot_v2 import _make_model
from sparsewm.train.train_wm import _amp_context, _build_dataset, _make_loader, _model_feature_window, _multistep_feature_weights, _scalar_or_twohot_loss, _split_dataset_indices
from sparsewm.utils.config import load_config
from sparsewm.utils.seed import seed_everything


ABLATION_MODES = ("normal", "zero_Sg", "shuffle_Sg", "init_Sg", "mean_Sg", "time_shift_Sg")
RUNS = (
    "slot_v2_competitive_k8_dropout02_pong",
    "slot_v2_competitive_k8_dropout04_pong",
    "slot_v2_competitive_k8_dropout02_seaquest",
    "slot_v2_competitive_k8_dropout04_seaquest",
)


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def _warm_memory_states(model, patches_seq: torch.Tensor, skip_update: bool = False) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    b = patches_seq.shape[0]
    slots, global_slots = model.initial_memory(b, patches_seq.device)
    states = [(slots, global_slots)]
    if not skip_update:
        for ti in range(patches_seq.shape[1]):
            slots, global_slots, _, _ = model.update_memory(patches_seq[:, ti], slots, global_slots)
            states.append((slots, global_slots))
    return slots, global_slots, states


def _shifted_state(states: list[tuple[torch.Tensor, torch.Tensor]], shift: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = max(0, len(states) - 1 - max(1, int(shift)))
    return states[idx]


def _apply_memory_ablation(
    model,
    slots: torch.Tensor,
    global_slots: torch.Tensor,
    mode: str,
    perm: torch.Tensor | None,
    shifted: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in ABLATION_MODES:
        raise ValueError(f"unknown ablation mode {mode}")
    b = slots.shape[0]
    if mode == "normal":
        return slots, global_slots
    if mode == "init_Sg":
        return model.initial_memory(b, slots.device)
    if mode == "zero_Sg":
        return torch.zeros_like(slots), torch.zeros_like(global_slots)
    if mode == "shuffle_Sg":
        assert perm is not None and perm.shape == (b,)
        return slots[perm], global_slots[perm]
    if mode == "mean_Sg":
        return slots.mean(dim=0, keepdim=True).expand_as(slots), global_slots.mean(dim=0, keepdim=True).expand_as(global_slots)
    if mode == "time_shift_Sg":
        assert shifted is not None
        return shifted
    raise ValueError(f"unknown ablation mode {mode}")


def _fixed_perm(batch_size: int, seed: int, batch_idx: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(batch_idx) * 1009)
    return torch.randperm(batch_size, generator=gen).to(device)


@torch.no_grad()
def _predict_with_ablation(model, dino_features: torch.Tensor, actions: torch.Tensor, mode: str, perm: torch.Tensor | None, time_shift: int) -> dict:
    b, s, _, _ = dino_features.shape
    t = s - 1
    adapted = model.adapter(dino_features[:, :t])
    current = adapted[:, -1]
    skip_update = mode == "init_Sg"
    slots, global_slots, states = _warm_memory_states(model, adapted[:, : t - 1], skip_update=skip_update)
    shifted = _shifted_state(states, time_shift) if mode == "time_shift_Sg" else None
    pred_s, pred_g = _apply_memory_ablation(model, slots, global_slots, mode, perm, shifted)
    out = model.predict_step(current, pred_s, pred_g, actions[:, -1], patch_dropout=0.0)
    out["slots_state"] = slots
    out["global_state"] = global_slots
    return out


@torch.no_grad()
def _one_step_metrics(model, batch: dict, device: torch.device, cfg: dict, twohot: SymLogTwoHot | None, mode: str, perm: torch.Tensor | None, time_shift: int) -> dict[str, torch.Tensor]:
    features = batch["features"].to(device, non_blocking=True)
    actions = batch["actions"].to(device, non_blocking=True)
    rewards = batch["rewards"].to(device, non_blocking=True)
    dones = batch["dones"].to(device, non_blocking=True)
    train_horizons = _multistep_feature_weights(cfg)
    prefix_len = features.shape[1] - max([1] + list(train_horizons.keys()))
    one_features = features[:, : prefix_len + 1]
    one_actions = actions[:, :prefix_len]
    one_rewards = rewards[:, :prefix_len]
    one_dones = dones[:, :prefix_len]
    with _amp_context(device, cfg):
        outputs = _predict_with_ablation(model, one_features, one_actions, mode, perm, time_shift)
        target_next = model.target_next_features(one_features[:, -1])
        loss_feature = cosine_feature_loss(outputs["pred_next_features"], target_next)
        loss_corr = local_correspondence_loss(
            outputs["pred_next_features"],
            target_next,
            radius=int(cfg.get("loss", {}).get("local_corr_radius", 1)),
            lambda_pos=float(cfg.get("loss", {}).get("local_corr_lambda_pos", 0.05)),
        )
        loss_reward = _scalar_or_twohot_loss(outputs["reward"], one_rewards[:, -1], twohot)
        loss_continue = continuation_loss(outputs["continue"], one_dones[:, -1])
        value_target = one_rewards.flip(1).cumsum(dim=1).flip(1)[:, -1]
        loss_value = _scalar_or_twohot_loss(outputs["value"], value_target, twohot)
    return {
        "val_feature": loss_feature,
        "val_corr": loss_corr,
        "val_reward": loss_reward,
        "val_continue": loss_continue,
        "val_value": loss_value,
    }


@torch.no_grad()
def _rollout_error(model, batch: dict, device: torch.device, cfg: dict, horizon: int, mode: str, perm: torch.Tensor | None, time_shift: int) -> torch.Tensor:
    features = batch["features"].to(device, non_blocking=True)
    actions = batch["actions"].to(device, non_blocking=True)
    b, s, _, _ = features.shape
    horizon = min(int(horizon), s - 1)
    initial_len = s - horizon
    if initial_len < 2:
        return torch.tensor(float("nan"), device=device)
    adapted = model.adapter(features[:, :initial_len])
    skip_update = mode == "init_Sg"
    slots, global_slots, states = _warm_memory_states(model, adapted[:, : initial_len - 1], skip_update=skip_update)
    current = adapted[:, initial_len - 1]
    errors = []
    for step in range(horizon):
        action_index = initial_len - 1 + step
        assert action_index < actions.shape[1]
        shifted = _shifted_state(states, time_shift) if mode == "time_shift_Sg" else None
        pred_s, pred_g = _apply_memory_ablation(model, slots, global_slots, mode, perm, shifted)
        out = model.predict_step(current, pred_s, pred_g, actions[:, action_index], patch_dropout=0.0)
        pred = out["pred_next_features"]
        target = model.target_next_features(features[:, initial_len + step])
        errors.append(cosine_feature_loss(pred, target))
        # Real future features are not used here; memory is updated only from pred.
        slots, global_slots, _, _ = model.update_memory(pred, slots, global_slots)
        states.append((slots, global_slots))
        current = pred
    return torch.stack(errors).mean()


@torch.no_grad()
def evaluate_mode(model, val_loader, rollout_loader, device: torch.device, cfg: dict, mode: str, seed: int, time_shift: int) -> dict[str, float]:
    model.eval()
    loss_cfg = cfg["loss"]
    twohot = SymLogTwoHot(int(loss_cfg.get("twohot_bins", 255))) if loss_cfg.get("symlog_twohot", True) else None
    max_batches = int(cfg.get("eval", {}).get("max_batches", 4))
    totals = {k: 0.0 for k in ("val_feature", "val_corr", "val_reward", "val_continue", "val_value")}
    count = 0
    for batch_idx, batch in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        b = int(batch["features"].shape[0])
        perm = _fixed_perm(b, seed, batch_idx, device) if mode == "shuffle_Sg" else None
        metrics = _one_step_metrics(model, batch, device, cfg, twohot, mode, perm, time_shift)
        for key in totals:
            totals[key] += float(metrics[key].detach().cpu())
        count += 1
    row = {k: v / max(1, count) for k, v in totals.items()}
    try:
        rollout_batch = next(iter(rollout_loader))
    except StopIteration:
        rollout_batch = None
    if rollout_batch is not None:
        rollout_batch_size = int(cfg.get("eval", {}).get("rollout_batch_size", 0))
        if rollout_batch_size > 0:
            rollout_batch = {k: v[:rollout_batch_size] if torch.is_tensor(v) else v for k, v in rollout_batch.items()}
        b = int(rollout_batch["features"].shape[0])
        perm = _fixed_perm(b, seed, 0, device) if mode == "shuffle_Sg" else None
        for horizon in cfg.get("eval", {}).get("rollout_horizons", [1, 5, 10]):
            row[f"rollout_{horizon}"] = float(_rollout_error(model, rollout_batch, device, cfg, int(horizon), mode, perm, time_shift).detach().cpu())
    return row


def _build_eval_loaders(cfg: dict):
    dataset = _build_dataset(cfg)
    _, val_idx = _split_dataset_indices(dataset, cfg)
    train_horizons = _multistep_feature_weights(cfg)
    train_window = _model_feature_window(cfg, rollout_horizon=max([1] + list(train_horizons.keys())))
    rollout_window = _model_feature_window(cfg, rollout_horizon=max([1] + [int(h) for h in cfg.get("eval", {}).get("rollout_horizons", [1, 5, 10])]))
    val_dataset = torch.utils.data.Subset(dataset.with_feature_window(train_window), val_idx)
    rollout_dataset = torch.utils.data.Subset(dataset.with_feature_window(rollout_window), val_idx)
    eval_batch_size = int(cfg.get("eval", {}).get("batch_size", cfg["data"]["batch_size"]))
    val_loader = _make_loader(val_dataset, cfg, shuffle=False, batch_size=eval_batch_size)
    rollout_loader = _make_loader(rollout_dataset, cfg, shuffle=False, batch_size=eval_batch_size)
    return dataset, val_loader, rollout_loader


def _load_model_and_data(cfg: dict, checkpoint: Path, device: torch.device):
    dataset, val_loader, rollout_loader = _build_eval_loaders(cfg)
    model = _make_model(cfg, dataset).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, val_loader, rollout_loader


def evaluate_checkpoint(cfg: dict, checkpoint: Path, output_dir: Path, mode: str, device: torch.device, seed: int, time_shift: int) -> dict:
    run = str(cfg.get("run_name", checkpoint.parent.name))
    model, val_loader, rollout_loader = _load_model_and_data(cfg, checkpoint, device)
    metrics = evaluate_mode(model, val_loader, rollout_loader, device, cfg, mode, seed, time_shift)
    row = {
        "run": run,
        "env_id": cfg.get("env_id", ""),
        "checkpoint": str(checkpoint),
        "ablation_mode": mode,
        "time_shift": time_shift if mode == "time_shift_Sg" else "",
        "nan_or_oom": "no",
    }
    row.update(metrics)
    if any(isinstance(v, float) and math.isnan(v) for v in metrics.values()):
        row["nan_or_oom"] = "nan"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{run}__{mode}.json"
    result_path.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
    return row


def _read_rows(output_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(output_dir.glob("*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def _with_deltas(rows: list[dict]) -> list[dict]:
    normal_by_run = {row["run"]: row for row in rows if row.get("ablation_mode") == "normal"}
    out = []
    for row in rows:
        normal = normal_by_run.get(row["run"], {})
        val_base = normal.get("val_feature")
        roll_base = normal.get("rollout_10")
        val = row.get("val_feature")
        roll = row.get("rollout_10")
        row["delta_val_feature_vs_normal"] = (val - val_base) if isinstance(val, (int, float)) and isinstance(val_base, (int, float)) else ""
        row["delta_rollout10_vs_normal"] = (roll - roll_base) if isinstance(roll, (int, float)) and isinstance(roll_base, (int, float)) else ""
        delta = row["delta_rollout10_vs_normal"]
        row["presence_effect"] = delta if row.get("ablation_mode") == "zero_Sg" else ""
        row["content_effect"] = delta if row.get("ablation_mode") == "shuffle_Sg" else ""
        row["mean_effect"] = delta if row.get("ablation_mode") == "mean_Sg" else ""
        row["time_effect"] = delta if row.get("ablation_mode") == "time_shift_Sg" else ""
        rel = delta / max(1e-8, abs(roll_base)) if isinstance(delta, (int, float)) and isinstance(roll_base, (int, float)) else 0.0
        row["memory_content_effective_flag"] = str(row.get("ablation_mode") in {"shuffle_Sg", "time_shift_Sg"} and rel > 0.10).lower()
        out.append(row)
    return out


def summarize(output_dir: Path) -> list[dict]:
    rows = _with_deltas(_read_rows(output_dir))
    fields = [
        "run",
        "env_id",
        "checkpoint",
        "ablation_mode",
        "time_shift",
        "val_feature",
        "val_corr",
        "val_reward",
        "val_continue",
        "val_value",
        "rollout_1",
        "rollout_5",
        "rollout_10",
        "delta_val_feature_vs_normal",
        "delta_rollout10_vs_normal",
        "presence_effect",
        "content_effect",
        "mean_effect",
        "time_effect",
        "memory_content_effective_flag",
        "nan_or_oom",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "memory_ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "memory_ablation_summary.md").open("w", encoding="utf-8") as f:
        f.write("# Slot V2 Memory Ablation\n\n")
        f.write("| run | mode | val feature | rollout 10 | delta rollout10 | content effective | NaN/OOM |\n")
        f.write("|---|---|---:|---:|---:|---|---|\n")
        for row in rows:
            f.write(
                f"| {row.get('run','')} | {row.get('ablation_mode','')} | {row.get('val_feature','')} | "
                f"{row.get('rollout_10','')} | {row.get('delta_rollout10_vs_normal','')} | "
                f"{row.get('memory_content_effective_flag','')} | {row.get('nan_or_oom','')} |\n"
            )
        f.write("\n`memory_content_effective_flag=true` when `shuffle_Sg` or `time_shift_Sg` worsens rollout_10 by more than 10% relative to normal.\n")
    return rows


def _apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.feature_dataset_path is not None:
        cfg.setdefault("data", {})["feature_dataset_path"] = args.feature_dataset_path
    if args.raw_dataset_path is not None:
        cfg.setdefault("data", {})["raw_dataset_path"] = args.raw_dataset_path
    if args.batch_size is not None:
        cfg.setdefault("eval", {})["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg.setdefault("data", {})["num_workers"] = args.num_workers
    if args.eval_max_batches is not None:
        cfg.setdefault("eval", {})["max_batches"] = args.eval_max_batches
    if args.rollout_batch_size is not None:
        cfg.setdefault("eval", {})["rollout_batch_size"] = args.rollout_batch_size
    if args.synthetic_if_missing:
        cfg.setdefault("data", {})["synthetic_if_missing"] = True
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--ablation-mode", default="normal", choices=(*ABLATION_MODES, "all"))
    parser.add_argument("--output-dir", default="outputs/slot_v2_ablation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--time-shift", type=int, default=2)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--feature_dataset_path", default=None)
    parser.add_argument("--raw_dataset_path", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--rollout_batch_size", type=int, default=None)
    parser.add_argument("--synthetic_if_missing", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if args.summarize:
        summarize(output_dir)
        print(output_dir / "memory_ablation_summary.md")
        return
    if args.checkpoint is None or args.config is None:
        raise ValueError("--checkpoint and --config are required unless --summarize is set")
    seed_everything(args.seed)
    cfg = _apply_overrides(load_config(args.config), args)
    checkpoint = Path(args.checkpoint)
    device = _device(args.device)
    modes = ABLATION_MODES if args.ablation_mode == "all" else (args.ablation_mode,)
    for mode in modes:
        row = evaluate_checkpoint(cfg, checkpoint, output_dir, mode, device, args.seed, args.time_shift)
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
