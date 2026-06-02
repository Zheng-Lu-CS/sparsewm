# Slot Final Report

FLOPs are approximate forward-pass estimates for batch=1 and exclude frozen DINO extraction because Stage A uses cached DINO features.

## FLOPs Breakdown

| component | FLOPs |
|---|---:|
| slot_updater_flops | 114819072 |
| global_updater_flops | 9601024 |
| predictor_transformer_flops | 609492992 |
| heads_flops | 18741760 |
| flops_forward_no_dino | 752654848 |

## Required Checks

- latent_memory vs current_only/cls_only/top-k baselines: compare this report against `outputs/final/*/summary.md`; mark inconclusive if validation/rollout losses are not lower.
- pong: structural_prior vs plain latent uses rollout_10 0.0597 vs 0.0622; state positive only if prior is lower.
- seaquest: structural_prior vs plain latent uses rollout_10 0.0027 vs 0.0019; state positive only if prior is lower.
- structural prior rollout_10: inspect the paired rows above; do not infer improvement without lower rollout_10.
- global entropy: `loss_global_entropy` near 0 means high normalized entropy; high values indicate poor broad coverage.
- dynamic slot collapse: lower `loss_diversity` and `loss_overlap` are better; large overlap can indicate collapse.
- FLOPs: compare `flops_forward_no_dino` with previous full-history/top-k reports using the same cached-DINO assumption.
- If metrics do not improve, report inconclusive/negative plainly.
