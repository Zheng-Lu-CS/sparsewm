# Final Stage A Report

This report summarizes offline DINO-feature world-model runs only. It does not include Stage B actor-critic training.

## Experiment Definitions

- `cls_only`
- `full_history`
- `structural_only`
- `random_k`
- `structural_random_k`
- `structural_random_k_fixed_indices_rollout`
- `current_only`

## Pong

| run | val feature | rollout 10 | mode | tokens | reduction | NaN/OOM |
|---|---:|---:|---|---:|---:|---|
| structural_random_k_fixed_indices_rollout | 0.0146 | 0.0344 | fixed_indices | 277 | 2.1264 | no |
| current_only | 0.0147 | 0.0388 | autoregressive | 69 | 8.5362 | no |
| cls_only | 0.0149 | 0.0516 | autoregressive | 85 | 6.9294 | no |
| structural_only | 0.015 | 0.0341 | autoregressive | 277 | 2.1264 | no |
| structural_random_k | 0.015 | 0.0359 | autoregressive | 277 | 2.1264 | no |
| full_history | 0.0155 | 0.0346 | autoregressive | 589 | 1.0 | no |
| random_k | 0.0177 | 0.0627 | autoregressive | 277 | 2.1264 | no |

Interpretation should prioritize validation feature loss and open-loop rollout losses. Do not overstate gains; mark inconclusive or negative outcomes when appropriate.

## Seaquest

| run | val feature | rollout 10 | mode | tokens | reduction | NaN/OOM |
|---|---:|---:|---|---:|---:|---|
| full_history | 0.0003 | 0.0013 | autoregressive | 589 | 1.0 | no |
| random_k | 0.0004 | 0.0011 | autoregressive | 277 | 2.1264 | no |
| structural_random_k_fixed_indices_rollout | 0.0004 | 0.0012 | fixed_indices | 277 | 2.1264 | no |
| structural_only | 0.0004 | 0.0015 | autoregressive | 277 | 2.1264 | no |
| cls_only | 0.0004 | 0.0016 | autoregressive | 85 | 6.9294 | no |
| current_only | 0.0004 | 0.0018 | autoregressive | 69 | 8.5362 | no |
| structural_random_k | 0.0004 | 0.0024 | autoregressive | 277 | 2.1264 | no |

Interpretation should prioritize validation feature loss and open-loop rollout losses. Do not overstate gains; mark inconclusive or negative outcomes when appropriate.
