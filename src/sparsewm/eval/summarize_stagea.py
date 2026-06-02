from __future__ import annotations

import argparse
import re
from pathlib import Path


LOSS_RE = re.compile(
    r"update=(?P<update>\d+)/(?P<total>\d+).*?"
    r"train/loss_total=(?P<total_loss>[-+0-9.eE]+).*?"
    r"feature=(?P<feature>[-+0-9.eE]+).*?"
    r"corr=(?P<corr>[-+0-9.eE]+).*?"
    r"reward=(?P<reward>[-+0-9.eE]+).*?"
    r"cont=(?P<cont>[-+0-9.eE]+).*?"
    r"value=(?P<value>[-+0-9.eE]+)"
)


def parse_last_metrics(log_path: Path) -> dict[str, float | int | str] | None:
    last = None
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = LOSS_RE.search(line)
        if match:
            last = match.groupdict()
    if last is None:
        return None
    return {
        "run": log_path.parent.name,
        "update": int(last["update"]),
        "loss_total": float(last["total_loss"]),
        "loss_feature": float(last["feature"]),
        "loss_corr": float(last["corr"]),
        "loss_reward": float(last["reward"]),
        "loss_continue": float(last["cont"]),
        "loss_value": float(last["value"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="sparseWM/outputs")
    parser.add_argument("--out", default="sparseWM/reports/stagea_formal_summary.md")
    args = parser.parse_args()
    rows = []
    for log_path in sorted(Path(args.outputs).glob("*/train.log")):
        metrics = parse_last_metrics(log_path)
        if metrics is not None:
            rows.append(metrics)
    rows.sort(key=lambda x: str(x["run"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("# Stage A Formal Summary\n\n")
        f.write("| run | update | loss_total | loss_feature | loss_corr | loss_reward | loss_continue | loss_value |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row['run']} | {row['update']} | {row['loss_total']:.4f} | "
                f"{row['loss_feature']:.4f} | {row['loss_corr']:.4f} | "
                f"{row['loss_reward']:.4f} | {row['loss_continue']:.4f} | {row['loss_value']:.4f} |\n"
            )
        f.write("\nLower `loss_feature` is the primary Stage A criterion for DINO feature-space prediction.\n")
    print(out)


if __name__ == "__main__":
    main()
