from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "src/sparsewm",
    "configs/final",
    "configs/slot_final",
    "scripts/final",
    "scripts/slot_final",
    "tests",
    "README.md",
    "requirements.txt",
    ".gitignore",
]
FORBIDDEN_EXT = {".pt", ".pth", ".ckpt", ".log", ".npz", ".mp4", ".npy"}


def fmt_size(num: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(num)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{num} B"


def main() -> None:
    print(f"snapshot_root={ROOT}")
    missing = [item for item in REQUIRED if not (ROOT / item).exists()]
    files = [p for p in ROOT.rglob("*") if p.is_file()]
    forbidden = [p for p in files if p.suffix.lower() in FORBIDDEN_EXT]
    checkpoint = [p for p in files if p.name == "checkpoint_last.pt" or p.name.startswith("checkpoint")]
    train_logs = [p for p in files if p.name == "train.log" or (p.name.startswith("train_") and p.suffix == ".log")]
    output_dirs = [p for p in ROOT.rglob("outputs") if p.is_dir()]
    total_size = sum(p.stat().st_size for p in files)
    largest = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:20]

    print(f"github_exists={ROOT.exists()}")
    print(f"file_count={len(files)}")
    print(f"total_size={fmt_size(total_size)}")
    print(f"missing_required={len(missing)}")
    for item in missing:
        print(f"  MISSING {item}")
    print(f"forbidden_ext_files={len(forbidden)}")
    for path in forbidden:
        print(f"  FORBIDDEN {path.relative_to(ROOT)}")
    print(f"checkpoint_files={len(checkpoint)}")
    for path in checkpoint:
        print(f"  CHECKPOINT {path.relative_to(ROOT)}")
    print(f"train_log_files={len(train_logs)}")
    for path in train_logs:
        print(f"  TRAIN_LOG {path.relative_to(ROOT)}")
    print(f"outputs_dirs={len(output_dirs)}")
    for path in output_dirs:
        print(f"  OUTPUTS_DIR {path.relative_to(ROOT)}")

    print("largest_files_top20:")
    for path in largest:
        print(f"  {fmt_size(path.stat().st_size):>10}  {path.relative_to(ROOT)}")

    if missing or forbidden or checkpoint or train_logs or output_dirs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
