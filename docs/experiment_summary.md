# Experiment Summary

This document summarizes existing lightweight reports. Full checkpoints, logs, and large output directories are intentionally omitted.

## Final Stage A Baselines

Experiments:

- `cls_only`
- `current_only`
- `full_history`
- `random_k`
- `structural_only`
- `structural_random_k`
- `structural_random_k_fixed_indices_rollout`

Lightweight summaries:

- `docs/results/final_stageA_report.md`
- `docs/results/final_pong_summary.csv`
- `docs/results/final_seaquest_summary.csv`

### Qualitative Findings

Pong: `structural_only`, `structural_random_k_fixed_indices_rollout`, and `full_history` have similar rollout-10 behavior around the strongest final baselines, while `current_only` is also competitive. This suggests Pong has limited historical dependence under the current setup.

Seaquest: history matters more. `full_history`, `random_k`, and `structural_random_k_fixed_indices_rollout` are stronger than `current_only` on rollout metrics. `structural_random_k` is less stable in autoregressive rollout, which supports the hard-selector drift hypothesis.

Positive:

- Fixed-index rollout is useful as a diagnostic for selector drift.
- Sparse memory can reduce token count while remaining competitive in some settings.

Negative or inconclusive:

- Structural top-k is not universally best.
- Current-only can be surprisingly strong in Pong, so gains should not be overstated.
- The final conclusion is about memory/selector failure modes, not a solved memory method.

## Slot Final v1

Experiments:

- `latent_memory`
- `structural_prior_latent_memory`

Lightweight summaries:

- `docs/results/slot_final_report.md`
- `docs/results/slot_final_summary.csv`

Slot_final v1 runs stably with fewer tokens. However, it does not clearly outperform the strongest final baselines. Structural prior can affect one-step behavior, but it is not a reliable rollout improvement.

Positive:

- Latent memory architecture runs end to end.
- Token count is lower than full-history and sparse-history baselines.
- Memory presence is useful.

Negative or inconclusive:

- Pong dynamic slots show collapse-like metrics.
- Seaquest slots look somewhat better, but memory content usage is still doubtful.
- Structural prior is not a stable rollout gain.

## Slot Final Memory Ablation

Modes:

- `normal`
- `zero_S`
- `zero_g`
- `zero_Sg`
- `shuffle_S`
- `shuffle_g`
- `shuffle_Sg`
- `init_Sg`

Lightweight summaries:

- `docs/results/slot_final_memory_ablation_summary.csv`
- `docs/results/slot_final_memory_ablation_summary.md`

Core interpretation:

`zero_Sg` and `zero_g` hurt, so memory presence matters. But `shuffle_Sg` often barely hurts, especially for Seaquest. Therefore v1 memory content is weakly sample-specific; it behaves more like useful nonzero context tokens or distribution anchors than truly aligned historical memory.

## Slot V2 Direction

Slot v2 is included as current development code:

- competitive dynamic slot update;
- global mean-pool GRU;
- train-only current patch dropout at 0.2 and 0.4;
- memory-only auxiliary global feature loss;
- v2 ablation with `mean_Sg` and `time_shift_Sg`.

Success should be judged by whether `shuffle_Sg` or `time_shift_Sg` makes rollout-10 noticeably worse, not merely by whether `zero_Sg` hurts.
