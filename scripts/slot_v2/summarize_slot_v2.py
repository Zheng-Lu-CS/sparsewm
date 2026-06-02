from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import yaml


RUNS = [
    "slot_v2_competitive_k8_dropout02_pong",
    "slot_v2_competitive_k8_dropout04_pong",
    "slot_v2_competitive_k8_dropout02_seaquest",
    "slot_v2_competitive_k8_dropout04_seaquest",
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


def parse_log(run_dir: Path) -> dict:
    row = {
        "run": run_dir.name,
        "env_id": "",
        "patch_dropout": "",
        "nan_or_oom": "no",
        "output_dir": str(run_dir),
    }
    cfg = _load_config(run_dir)
    if cfg:
        row["env_id"] = cfg.get("env_id", "")
        row["patch_dropout"] = cfg.get("slot_v2", {}).get("current_patch_dropout", "")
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
    row["patch_dropout"] = row.get("patch_dropout", row.get("patch_dropout", ""))
    row["val_feature"] = row.get("val_feature", "")
    row["val_corr"] = row.get("val_corr", "")
    row["val_reward"] = row.get("val_reward", "")
    row["val_continue"] = row.get("val_continue", "")
    row["val_value"] = row.get("val_value", "")
    row["rollout_1"] = row.get("rollout_1", "")
    row["rollout_5"] = row.get("rollout_5", "")
    row["rollout_10"] = row.get("rollout_10", "")
    row["total_tokens"] = row.get("memory_total_tokens", "")
    row["loss_mem_aux"] = row.get("loss_mem_aux", "")
    row["loss_diversity"] = row.get("loss_diversity", "")
    row["loss_overlap"] = row.get("loss_overlap", "")
    row["train_current_patch_dropout_rate"] = row.get("train_current_patch_dropout_rate", "")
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
        "patch_dropout",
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
        "loss_mem_aux",
        "loss_diversity",
        "loss_overlap",
        "train_current_patch_dropout_rate",
        "nan_or_oom",
        "output_dir",
    ]
    root.mkdir(parents=True, exist_ok=True)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# Slot V2 Summary\n\n")
        f.write("| run | env | dropout | update | val feature | rollout 10 | tokens | mem aux | diversity | overlap | NaN/OOM |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for row in rows:
            f.write(
                f"| {row.get('run','')} | {row.get('env_id','')} | {fmt(row.get('patch_dropout'))} | {fmt(row.get('update'))} | "
                f"{fmt(row.get('val_feature'))} | {fmt(row.get('rollout_10'))} | {fmt(row.get('total_tokens'))} | "
                f"{fmt(row.get('loss_mem_aux'))} | {fmt(row.get('loss_diversity'))} | {fmt(row.get('loss_overlap'))} | "
                f"{fmt(row.get('nan_or_oom'))} |\n"
            )
    write_report(root, rows)
    return rows


def write_report(root: Path, rows: list[dict]) -> None:
    with (root / "slot_v2_report.md").open("w", encoding="utf-8") as f:
        f.write("# Slot V2 Report\n\n")
        f.write("Slot V2 uses competitive dynamic slots, mean-pool recurrent global slots, train-only current patch dropout, and a memory-only global feature auxiliary loss.\n\n")
        f.write("## Required Checks\n\n")
        f.write("- Compare against `outputs/final/*/summary.csv` and `outputs/slot_final/summary.csv` without moving or overwriting old runs.\n")
        f.write("- Token count should be `N + Ks + Kg + 1 + 3`; for N=64, Ks=8, Kg=2 this is 78.\n")
        f.write("- `train/current_patch_dropout_rate` should be non-zero only during training logs; validation and rollout use clean current patches.\n")
        f.write("- Memory ablation success depends on `shuffle_Sg` or `time_shift_Sg` worsening rollout_10, not merely `zero_Sg`.\n\n")
        f.write("## Runs\n\n")
        f.write("| run | env | dropout | val feature | rollout 10 | tokens | NaN/OOM |\n")
        f.write("|---|---|---:|---:|---:|---:|---|\n")
        for row in rows:
            f.write(
                f"| {row.get('run','')} | {row.get('env_id','')} | {fmt(row.get('patch_dropout'))} | "
                f"{fmt(row.get('val_feature'))} | {fmt(row.get('rollout_10'))} | "
                f"{fmt(row.get('total_tokens'))} | {fmt(row.get('nan_or_oom'))} |\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/slot_v2")
    parser.add_argument("--runs", nargs="*", default=RUNS)
    args = parser.parse_args()
    root = Path(args.root)
    write_outputs(root, args.runs)
    print(root / "slot_v2_report.md")


if __name__ == "__main__":
    main()
