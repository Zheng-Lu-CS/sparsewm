from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


RUNS = [
    "cls_only",
    "full_history",
    "structural_only",
    "random_k",
    "structural_random_k",
    "structural_random_k_fixed_indices_rollout",
    "current_only",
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


def parse_log(path: Path, env_name: str) -> dict:
    row: dict = {
        "run": path.parent.name,
        "env_id": env_name,
        "seed": 1,
        "nan_or_oom": "no",
        "output_dir": str(path.parent),
    }
    if not path.exists():
        row["nan_or_oom"] = "missing_log"
        return row
    text = path.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()
    if "outofmemory" in lower or "out of memory" in lower or "cuda oom" in lower:
        row["nan_or_oom"] = "oom"
    if "non-finite" in lower:
        row["nan_or_oom"] = "nan"
    setup_line = ""
    last_line = ""
    for line in text.splitlines():
        if "Stage A-clean setup:" in line:
            setup_line = line
        if "update=" in line and "train/loss_feature=" in line:
            last_line = line
    for line in (setup_line, last_line):
        for key, value in KEY_RE.findall(line):
            clean = key.replace("/", "_").replace("-", "_")
            row[clean] = _parse_value(value)
            if clean.startswith(("train_loss", "val_loss", "val_rollout")) and str(value).lower() == "nan":
                row["nan_or_oom"] = "nan"
    match = re.search(r"update=(\d+)/(\d+)", last_line)
    if match:
        row["update"] = int(match.group(1))
        row["target_updates"] = int(match.group(2))
    row["rollout_mode"] = row.get("rollout_mode", row.get("rollout_mode", "autoregressive"))
    return row


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)


def sorted_rows(rows: list[dict]) -> list[dict]:
    return sorted(
        rows,
        key=lambda r: (
            float(r.get("val_loss_feature", math.inf)) if isinstance(r.get("val_loss_feature"), (int, float)) else math.inf,
            float(r.get("val_rollout_feature_10", math.inf)) if isinstance(r.get("val_rollout_feature_10"), (int, float)) else math.inf,
            str(r.get("run", "")),
        ),
    )


def write_summary(root: Path, env_name: str) -> list[dict]:
    rows = [parse_log(root / env_name / run / "train.log", env_name) for run in RUNS]
    rows = sorted_rows(rows)
    fields = [
        "run",
        "env_id",
        "seed",
        "update",
        "train_loss_feature",
        "val_loss_feature",
        "val_loss_corr",
        "val_loss_reward",
        "val_loss_continue",
        "val_loss_value",
        "val_rollout_feature_1",
        "val_rollout_feature_5",
        "val_rollout_feature_10",
        "rollout_mode",
        "memory_total_tokens",
        "memory_token_reduction_vs_full_history",
        "nan_or_oom",
        "output_dir",
    ]
    out_dir = root / env_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write(f"# Final Stage A Summary: {env_name}\n\n")
        f.write("Sorted by `val_feature`, then `rollout_10`.\n\n")
        f.write("| run | update | val feature | rollout 1 | rollout 5 | rollout 10 | rollout mode | tokens | reduction | NaN/OOM |\n")
        f.write("|---|---:|---:|---:|---:|---:|---|---:|---:|---|\n")
        for row in rows:
            f.write(
                "| "
                + " | ".join(
                    [
                        fmt(row.get("run")),
                        fmt(row.get("update")),
                        fmt(row.get("val_loss_feature")),
                        fmt(row.get("val_rollout_feature_1")),
                        fmt(row.get("val_rollout_feature_5")),
                        fmt(row.get("val_rollout_feature_10")),
                        fmt(row.get("rollout_mode")),
                        fmt(row.get("memory_total_tokens")),
                        fmt(row.get("memory_token_reduction_vs_full_history")),
                        fmt(row.get("nan_or_oom")),
                    ]
                )
                + " |\n"
            )
        f.write("\n## Comparison Notes\n\n")
        f.write("- `current_only` tests whether history is needed at all.\n")
        f.write("- `cls_only` is the global-mean history baseline.\n")
        f.write("- `full_history` is the dense-token upper baseline.\n")
        f.write("- `structural_random_k` is the main sparse-history method.\n")
        f.write("- `structural_random_k_fixed_indices_rollout` isolates fixed-index rollout behavior without repeated selector reranking on predicted features.\n")
        f.write("- Report inconclusive or negative results plainly when sparse variants do not improve the relevant metrics.\n")
    return rows


def write_final_report(root: Path, envs: list[str]) -> None:
    with (root / "final_stageA_report.md").open("w", encoding="utf-8") as f:
        f.write("# Final Stage A Report\n\n")
        f.write("This report summarizes offline DINO-feature world-model runs only. It does not include Stage B actor-critic training.\n\n")
        f.write("## Experiment Definitions\n\n")
        for run in RUNS:
            f.write(f"- `{run}`\n")
        for env_name in envs:
            summary = root / env_name / "summary.csv"
            if not summary.exists():
                continue
            f.write(f"\n## {env_name}\n\n")
            rows = list(csv.DictReader(summary.open("r", encoding="utf-8")))
            f.write("| run | val feature | rollout 10 | mode | tokens | reduction | NaN/OOM |\n")
            f.write("|---|---:|---:|---|---:|---:|---|\n")
            for row in rows:
                f.write(
                    f"| {row.get('run','')} | {row.get('val_loss_feature','')} | {row.get('val_rollout_feature_10','')} | "
                    f"{row.get('rollout_mode','')} | {row.get('memory_total_tokens','')} | "
                    f"{row.get('memory_token_reduction_vs_full_history','')} | {row.get('nan_or_oom','')} |\n"
                )
            f.write("\nInterpretation should prioritize validation feature loss and open-loop rollout losses. Do not overstate gains; mark inconclusive or negative outcomes when appropriate.\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/final")
    parser.add_argument("--envs", nargs="+", default=["Pong", "Seaquest"])
    args = parser.parse_args()
    root = Path(args.root)
    for env_name in args.envs:
        write_summary(root, env_name)
    write_final_report(root, args.envs)
    print(root / "final_stageA_report.md")


if __name__ == "__main__":
    main()
