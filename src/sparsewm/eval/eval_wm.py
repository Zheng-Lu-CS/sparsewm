from __future__ import annotations

import argparse

from sparsewm.train.train_wm import train
from sparsewm.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_updates", type=int, default=1)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg.setdefault("train", {})["max_updates"] = args.max_updates
    out = train(cfg, args.config, max_updates_override=args.max_updates)
    print(f"Eval smoke run complete: {out}")


if __name__ == "__main__":
    main()
