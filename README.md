# SparseWM / DRSM: Dense Current Perception + Sparse / Latent Historical Memory for Visual World Models

SparseWM / DRSM is a Stage A research prototype for offline visual world-model learning on Atari random data. It trains on cached DINO patch features rather than raw pixels, and predicts next-frame dense DINO patch features, reward, continue, and value. The project compares current-only prediction, full-history memory, sparse patch memory, v1 latent slot memory, and the current v2 direction: competitive latent slots with recurrent global memory.

This is not a polished reinforcement-learning agent. By default, this repository snapshot focuses on Stage A world-model training, feature prediction, open-loop rollout evaluation, and memory ablation. Cached DINO features are required for fast training and are intentionally not included in this GitHub-ready snapshot.

## Project Status

- Research prototype, suitable for collaborators who want to reproduce and extend experiments.
- Stage A world-model training only by default.
- No complete actor-critic agent is included as the main result.
- Large datasets, cached DINO features, checkpoints, logs, and visualizations are omitted.
- v2 competitive slot memory is included as current development code.

## Repository Structure

- `src/sparsewm/data`: cached feature datasets, replay utilities, and Atari data collection helpers.
- `src/sparsewm/encoders`: DINOv2 patch encoder and feature-cache tooling.
- `src/sparsewm/envs`: Atari wrappers and environment helpers.
- `src/sparsewm/models`: adapters, transformer world models, sparse memory, v1 slot memory, v2 competitive slot memory, heads.
- `src/sparsewm/train`: Stage A training entrypoints for final baselines, slot_final v1, and slot_v2.
- `src/sparsewm/eval`: rollout, summary, and memory ablation utilities.
- `src/sparsewm/losses`: feature, correspondence, reward/continue/value losses.
- `src/sparsewm/utils`: config loading, seeding, logging, tensor helpers.
- `configs/final`: seven Stage A baseline configs.
- `configs/slot_final`: v1 latent memory configs.
- `configs/slot_v2`: v2 competitive slot memory configs.
- `scripts/final`: final baseline launch and summary scripts.
- `scripts/slot_final`: v1 launch, summary, and memory-ablation scripts.
- `scripts/slot_v2`: v2 smoke, full 4-GPU, summary, and ablation scripts.
- `tests`: unit tests and future-leakage checks.
- `docs`: project overview, reproduction guide, artifact policy, and lightweight result summaries.

## Installation

Python 3.10 or newer is recommended.

```bash
conda create -n sparsewm python=3.10 -y
conda activate sparsewm
```

Install PyTorch for your CUDA/server environment first. For example, follow the selector at <https://pytorch.org/get-started/locally/>. CPU-only installs are enough for small tests and smoke runs, but long experiments are intended for GPUs.

```bash
pip install -e .
pip install -r requirements.txt
```

If you need Atari ROM support:

```bash
AutoROM --accept-license
```

## Data

Large Atari random datasets and cached DINO features are not included. Expected layout:

```text
data/atari/Pong_random.pt
data/atari/Pong_random_dino.pt
data/atari/Seaquest_random.pt
data/atari/Seaquest_random_dino.pt
```

The raw `.pt` files contain observations/actions/rewards/dones. The `_dino.pt` files contain cached DINO patch features aligned with the same transitions. Generate or obtain these files separately before running full experiments.

## Reproduction

Commands may need path, CUDA, batch size, and data-cache adjustments depending on the server.

Run tests:

```bash
python -m compileall src
pytest tests
```

Run a v1 slot memory smoke test:

```bash
bash scripts/slot_final/smoke_slot_final.sh
```

Run final Stage A baselines:

```bash
bash scripts/final/run_final_pong_seaquest_4gpu.sh
bash scripts/final/summarize_final.sh
```

Run slot_final v1:

```bash
bash scripts/slot_final/run_slot_final_4gpu.sh
bash scripts/slot_final/eval_memory_ablation.sh
```

Run slot_v2:

```bash
bash scripts/slot_v2/smoke_slot_v2.sh
bash scripts/slot_v2/run_slot_v2_4gpu.sh
bash scripts/slot_v2/summarize_slot_v2.sh
```

## Experiments

Final Stage A baselines:

- `cls_only`
- `current_only`
- `full_history`
- `random_k`
- `structural_only`
- `structural_random_k`
- `structural_random_k_fixed_indices_rollout`

Slot final v1:

- `latent_memory`
- `structural_prior_latent_memory`

Slot final v1 memory ablation modes:

- `normal`
- `zero_S`
- `zero_g`
- `zero_Sg`
- `shuffle_S`
- `shuffle_g`
- `shuffle_Sg`
- `init_Sg`

Slot v2 current direction:

- competitive dynamic slot update
- global mean-pool GRU memory
- current patch dropout at 0.2 and 0.4 during training only
- memory-only auxiliary global prediction loss
- post-training memory-content ablation

## Key Idea

The current frame remains dense: all DINO patch tokens `P_t` are visible to the predictor. History is compressed either into sparse selected patch memory or into latent memory slots. The final baseline experiments show that hard patch selection can drift during autoregressive rollout. The v1 latent-memory experiments show that nonzero memory tokens help, but ablation suggests their content is weakly sample-specific. The v2 goal is to make memory content more sample-specific and time-aligned.

## Results Summary

Do not overclaim these results. The included reports are lightweight summaries only:

- `docs/results/final_stageA_report.md`
- `docs/results/final_pong_summary.csv`
- `docs/results/final_seaquest_summary.csv`
- `docs/results/slot_final_report.md`
- `docs/results/slot_final_summary.csv`
- `docs/results/slot_final_memory_ablation_summary.md`

Qualitatively, Pong is relatively strong even with current-only prediction, while Seaquest benefits more from history. `structural_random_k_fixed_indices_rollout` mitigates selector drift compared with repeated hard selection during rollout. Slot_final v1 runs stably with fewer tokens, but does not clearly beat the stronger final baselines. Its memory ablation indicates memory presence is useful, while shuffled memory content is often not damaging enough, motivating v2.

Large logs, checkpoints, feature caches, and visual outputs are omitted.

## Development Notes

To avoid future leakage:

- predictor inputs must use only current and past features;
- rollout must update memory from predicted features, not true future features;
- target future features may be used only for loss/evaluation;
- train-only patch dropout must not affect targets, memory update, validation, or rollout.

Run:

```bash
pytest tests
python -m compileall src
```

## Citation, Acknowledgements, License

This project uses DINOv2-style cached patch features and Atari/Gymnasium tooling. Please cite upstream tools as appropriate in derivative work.

No final license has been selected yet. See `LICENSE_PENDING.md`.

---

# 中文说明

SparseWM / DRSM 是一个用于离线视觉 world model 的 Stage A 研究原型。项目使用 cached DINO patch features，而不是直接从 pixel 端到端训练；模型预测下一帧 dense DINO patch features、reward、continue 和 value。当前主要比较 current-only、full-history、sparse patch memory、v1 latent slot memory，以及正在开发的 v2 competitive slot memory。

这不是一个完整、成熟的强化学习 agent。默认重点是 Stage A world model、feature prediction、多步 open-loop rollout、memory 结构和 memory ablation。大型数据、DINO cache、checkpoint、训练日志和可视化结果不包含在这个 GitHub 快照中。

## 项目状态

- 研究原型，适合合作者复现实验和继续开发。
- 默认只覆盖 Stage A world model。
- 当前没有把 actor-critic agent 作为主结果发布。
- 需要单独准备 cached DINO features 才能快速训练。
- v2 competitive slot memory 代码已包含。

## 数据说明

GitHub 快照不包含 `.pt` 数据或 DINO cache。请单独生成或获取：

```text
data/atari/Pong_random.pt
data/atari/Pong_random_dino.pt
data/atari/Seaquest_random.pt
data/atari/Seaquest_random_dino.pt
```

## 复现入口

```bash
python -m compileall src
pytest tests
bash scripts/final/run_final_pong_seaquest_4gpu.sh
bash scripts/slot_final/run_slot_final_4gpu.sh
bash scripts/slot_final/eval_memory_ablation.sh
bash scripts/slot_v2/smoke_slot_v2.sh
bash scripts/slot_v2/run_slot_v2_4gpu.sh
```

不同服务器需要调整 CUDA、数据路径、batch size 和 worker 数。

## 核心发现

当前 dense perception 保留完整 `P_t`；历史信息通过 sparse patch memory 或 latent slots 压缩。final 实验显示 hard selector 在 rollout 中可能产生 identity drift。slot_final v1 能稳定训练，但 memory ablation 表明 memory presence 有用、memory content 的样本相关性较弱。v2 的目标是通过 competitive slots、mean-pool GRU global memory 和 train-only current patch dropout，让 memory content 真正变得样本相关、时间相关。
