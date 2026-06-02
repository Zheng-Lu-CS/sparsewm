from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import yaml


RUNS = [
    "slot_final_latent_memory_pong",
    "slot_final_structural_prior_latent_memory_pong",
    "slot_final_latent_memory_seaquest",
    "slot_final_structural_prior_latent_memory_seaquest",
]
KEY_RE = re.compile(r"([A-Za-z0-9_./-]+)=([^ ]+)")


def _parse_value(value: str):
    try:
        if value.lower() in {"nan", "inf", "-inf"}:
            return value.lower()
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except ValueError:
        return value


def _load_config(run_dir: Path) -> dict:
    path = run_dir / "config.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def estimate_flops(num_patches: int = 64, dynamic_slots: int = 24, global_slots: int = 2, d_model: int = 512, heads: int = 8, depth: int = 2, mlp_ratio: float = 4.0) -> dict[str, int]:
    # Approximate multiply-add FLOPs for batch=1, cached-DINO excluded.
    n = int(num_patches)
    ks = int(dynamic_slots)
    kg = int(global_slots)
    d = int(d_model)
    hidden = int(d * mlp_ratio)
    tokens = n + ks + kg + 1 + 3
    slot_attn = 4 * ks * d * d + 2 * ks * n * d
    slot_gru = 6 * ks * d * d
    slot_mlp = 2 * ks * d * hidden
    slot_updater = slot_attn + slot_gru + slot_mlp
    global_attn = 4 * kg * d * d + 2 * kg * n * d
    global_gru = 6 * kg * d * d
    global_mlp = 2 * kg * d * hidden
    global_updater = global_attn + global_gru + global_mlp + n * d
    block = 4 * tokens * d * d + 2 * tokens * tokens * d + 2 * tokens * d * hidden
    transformer = depth * block
    heads_flops = n * d * d + 3 * (2 * d * d + d * 255)
    total = slot_updater + global_updater + transformer + heads_flops
    return {
        "slot_updater_flops": int(slot_updater),
        "global_updater_flops": int(global_updater),
        "predictor_transformer_flops": int(transformer),
        "heads_flops": int(heads_flops),
        "total_flops": int(total),
    }


def parse_log(run_dir: Path) -> dict:
    row = {
        "run": run_dir.name,
        "env_id": "",
        "nan_or_oom": "no",
        "output_dir": str(run_dir),
    }
    cfg = _load_config(run_dir)
    d = 512
    ks = 24
    kg = 2
    n = 64
    if cfg:
        row["env_id"] = cfg.get("env_id", "")
        model_cfg = cfg.get("model", {})
        slot_cfg = cfg.get("slot_memory", {})
        d = int(model_cfg.get("d_model", d))
        ks = int(slot_cfg.get("dynamic_slots", ks))
        kg = int(slot_cfg.get("global_slots", kg))
        n = int(cfg.get("dino", {}).get("num_patches", n))
    log_path = run_dir / "train.log"
    if not log_path.exists():
        row["nan_or_oom"] = "missing_log"
        return row
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()
    if "outofmemory" in lower or "out of memory" in lower or "cuda oom" in lower:
        row["nan_or_oom"] = "oom"
    if "non-finite" in lower:
        row["nan_or_oom"] = "nan"
    last = ""
    for line in text.splitlines():
        if "update=" in line and "loss/total=" in line:
            last = line
    for key, value in KEY_RE.findall(last):
        clean = key.replace("/", "_").replace("-", "_")
        row[clean] = _parse_value(value)
        if str(value).lower() == "nan":
            row["nan_or_oom"] = "nan"
    match = re.search(r"update=(\d+)/(\d+)", last)
    if match:
        row["update"] = int(match.group(1))
        row["target_updates"] = int(match.group(2))
    if isinstance(row.get("memory_dynamic_slots"), int):
        ks = int(row["memory_dynamic_slots"])
    if isinstance(row.get("memory_global_slots"), int):
        kg = int(row["memory_global_slots"])
    if isinstance(row.get("memory_total_tokens"), int):
        n = int(row["memory_total_tokens"]) - ks - kg - 1 - 3
    flops = estimate_flops(max(1, n), ks, kg, d)
    row.update(flops)
    row["flops_forward_no_dino"] = flops["total_flops"]
    row["val_feature"] = row.get("val_feature", "")
    row["val_corr"] = row.get("val_corr", "")
    row["val_reward"] = row.get("val_reward", "")
    row["val_continue"] = row.get("val_continue", "")
    row["val_value"] = row.get("val_value", "")
    row["rollout_1"] = row.get("rollout_1", "")
    row["rollout_5"] = row.get("rollout_5", "")
    row["rollout_10"] = row.get("rollout_10", "")
    row["total_tokens"] = row.get("memory_total_tokens", "")
    row["loss_struct_prior"] = row.get("loss_struct_prior", "")
    row["loss_diversity"] = row.get("loss_diversity", "")
    row["loss_overlap"] = row.get("loss_overlap", "")
    row["loss_global_entropy"] = row.get("loss_global_entropy", "")
    return row


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)


def write_outputs(root: Path, runs: list[str]) -> list[dict]:
    rows = [parse_log(root / run) for run in runs]
    fields = [
        "run",
        "env_id",
        "update",
        "val_feature",
        "val_corr",
        "val_reward",
        "val_continue",
        "val_value",
        "rollout_1",
        "rollout_5",
        "rollout_10",
        "total_tokens",
        "flops_forward_no_dino",
        "slot_updater_flops",
        "global_updater_flops",
        "predictor_transformer_flops",
        "heads_flops",
        "loss_struct_prior",
        "loss_diversity",
        "loss_overlap",
        "loss_global_entropy",
        "nan_or_oom",
        "output_dir",
    ]
    root.mkdir(parents=True, exist_ok=True)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# Slot Final Summary\n\n")
        f.write("| run | env | update | val feature | rollout 10 | tokens | FLOPs no DINO | struct | diversity | overlap | global entropy | NaN/OOM |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for row in rows:
            f.write(
                f"| {row.get('run','')} | {row.get('env_id','')} | {fmt(row.get('update'))} | {fmt(row.get('val_feature'))} | "
                f"{fmt(row.get('rollout_10'))} | {fmt(row.get('total_tokens'))} | {fmt(row.get('flops_forward_no_dino'))} | "
                f"{fmt(row.get('loss_struct_prior'))} | {fmt(row.get('loss_diversity'))} | {fmt(row.get('loss_overlap'))} | "
                f"{fmt(row.get('loss_global_entropy'))} | {fmt(row.get('nan_or_oom'))} |\n"
            )
    write_report(root, rows)
    return rows


def _find(rows: list[dict], name: str) -> dict | None:
    for row in rows:
        if row.get("run") == name:
            return row
    return None


def write_report(root: Path, rows: list[dict]) -> None:
    with (root / "slot_final_report.md").open("w", encoding="utf-8") as f:
        f.write("# Slot Final Report\n\n")
        f.write("FLOPs are approximate forward-pass estimates for batch=1 and exclude frozen DINO extraction because Stage A uses cached DINO features.\n\n")
        sample = rows[0] if rows else {}
        f.write("## FLOPs Breakdown\n\n")
        f.write("| component | FLOPs |\n|---|---:|\n")
        for key in ("slot_updater_flops", "global_updater_flops", "predictor_transformer_flops", "heads_flops", "flops_forward_no_dino"):
            f.write(f"| {key} | {sample.get(key, '')} |\n")
        f.write("\n## Required Checks\n\n")
        f.write("- latent_memory vs current_only/cls_only/top-k baselines: compare this report against `outputs/final/*/summary.md`; mark inconclusive if validation/rollout losses are not lower.\n")
        for env in ("pong", "seaquest"):
            plain = _find(rows, f"slot_final_latent_memory_{env}")
            prior = _find(rows, f"slot_final_structural_prior_latent_memory_{env}")
            if plain and prior:
                f.write(
                    f"- {env}: structural_prior vs plain latent uses rollout_10 {fmt(prior.get('rollout_10'))} vs {fmt(plain.get('rollout_10'))}; "
                    "state positive only if prior is lower.\n"
                )
        f.write("- structural prior rollout_10: inspect the paired rows above; do not infer improvement without lower rollout_10.\n")
        f.write("- global entropy: `loss_global_entropy` near 0 means high normalized entropy; high values indicate poor broad coverage.\n")
        f.write("- dynamic slot collapse: lower `loss_diversity` and `loss_overlap` are better; large overlap can indicate collapse.\n")
        f.write("- FLOPs: compare `flops_forward_no_dino` with previous full-history/top-k reports using the same cached-DINO assumption.\n")
        f.write("- If metrics do not improve, report inconclusive/negative plainly.\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/slot_final")
    parser.add_argument("--runs", nargs="*", default=RUNS)
    args = parser.parse_args()
    root = Path(args.root)
    write_outputs(root, args.runs)
    print(root / "slot_final_report.md")


if __name__ == "__main__":
    main()
