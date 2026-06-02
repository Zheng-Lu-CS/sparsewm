# Artifact Policy

This GitHub snapshot intentionally excludes large or machine-specific artifacts.

Excluded:

- checkpoints: `*.pt`, `*.pth`, `*.ckpt`
- cached DINO features and datasets: `data/**/*.pt`, `data/**/*.npz`
- complete `outputs/` trees
- training logs: `*.log`, `train.log`, `train_*.log`
- selected patch archives: `*.npz`
- visualizations: `*.png`, `*.jpg`, videos
- experiment trackers: `wandb/`, `tensorboard/`, `runs/`

Included:

- source code
- configs
- launch and summary scripts
- tests
- lightweight result summaries copied into `docs/results`

To reproduce full experiments, regenerate data and cached DINO features or obtain them from the project owner. To compare exact checkpoints, request checkpoint artifacts separately; they are not part of this clean GitHub-ready snapshot.
