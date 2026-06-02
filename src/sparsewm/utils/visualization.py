from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _to_numpy(x):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            if x.dtype in (torch.bfloat16, torch.float16):
                x = x.float()
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def save_selection_npz(path: str | Path, indices, types, scores) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        selected_indices=_to_numpy(indices),
        selected_types=_to_numpy(types),
        selected_scores=_to_numpy(scores).astype(np.float32, copy=False),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=16)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    selections = sorted(run_dir.glob("selected_*.npz"))
    print(f"Found {len(selections)} selection files in {run_dir}. Showing up to {args.num_samples}.")
    for path in selections[: args.num_samples]:
        data = np.load(path)
        print(path.name, data["selected_indices"].shape, data["selected_types"].shape, data["selected_scores"].shape)


if __name__ == "__main__":
    main()
