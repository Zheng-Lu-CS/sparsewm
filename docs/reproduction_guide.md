# Reproduction Guide

## 1. Environment

Python 3.10+ is recommended.

```bash
conda create -n sparsewm python=3.10 -y
conda activate sparsewm
```

Install a PyTorch build that matches your CUDA driver and server:

```bash
# Choose the exact command from https://pytorch.org/get-started/locally/
pip install torch torchvision torchaudio
```

Then install the project:

```bash
pip install -e .
pip install -r requirements.txt
```

For Atari:

```bash
AutoROM --accept-license
```

## 2. Data Preparation

This GitHub snapshot does not include large `.pt` datasets or DINO feature caches. Prepare them separately.

Expected layout:

```text
data/atari/Pong_random.pt
data/atari/Pong_random_dino.pt
data/atari/Seaquest_random.pt
data/atari/Seaquest_random_dino.pt
```

Raw Atari random data can be collected with:

```bash
bash scripts/collect_atari_random.sh
```

DINO features can be cached with:

```bash
bash scripts/cache_dino_features.sh
```

Server-specific paths and batch sizes may need adjustment.

## 3. Smoke Tests

Run unit tests:

```bash
python -m compileall src
pytest tests
```

Run v1 slot smoke:

```bash
bash scripts/slot_final/smoke_slot_final.sh
```

Run v2 slot smoke:

```bash
bash scripts/slot_v2/smoke_slot_v2.sh
```

## 4. Final Stage A Baselines

```bash
bash scripts/final/run_final_pong_seaquest_4gpu.sh
bash scripts/final/summarize_final.sh
```

The seven final baselines are:

- `cls_only`
- `current_only`
- `full_history`
- `random_k`
- `structural_only`
- `structural_random_k`
- `structural_random_k_fixed_indices_rollout`

## 5. Slot Final v1

```bash
bash scripts/slot_final/run_slot_final_4gpu.sh
bash scripts/slot_final/eval_memory_ablation.sh
```

## 6. Slot V2

```bash
bash scripts/slot_v2/run_slot_v2_4gpu.sh
bash scripts/slot_v2/eval_memory_ablation_v2.sh
bash scripts/slot_v2/summarize_slot_v2.sh
```

Default planned mapping:

- GPU0: Pong, dropout 0.2
- GPU1: Pong, dropout 0.4
- GPU2: Seaquest, dropout 0.2
- GPU3: Seaquest, dropout 0.4

## 7. No Future Leakage

During rollout, real future features are used only as targets. Memory must be updated from predicted features. The tests include regression checks for this behavior.
