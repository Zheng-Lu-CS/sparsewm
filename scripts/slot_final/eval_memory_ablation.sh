#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"

OUT_ROOT="${OUT_ROOT:-outputs/slot_final_ablation}"
SLOT_ROOT="${SLOT_ROOT:-outputs/slot_final}"
GPU_IDS=(${GPU_IDS:-0 1 2 3})
MODE="${MODE:-all}"
SEED="${SEED:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-4}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"

RUNS=(
  slot_final_latent_memory_pong
  slot_final_structural_prior_latent_memory_pong
  slot_final_latent_memory_seaquest
  slot_final_structural_prior_latent_memory_seaquest
)

mkdir -p "${OUT_ROOT}"
rm -f "${OUT_ROOT}"/*.json "${OUT_ROOT}"/memory_ablation_summary.csv "${OUT_ROOT}"/memory_ablation_summary.md
nvidia-smi || true

for i in "${!RUNS[@]}"; do
  run="${RUNS[$i]}"
  gpu="${GPU_IDS[$i]}"
  checkpoint="${SLOT_ROOT}/${run}/checkpoint_last.pt"
  config="configs/slot_final/${run}.yaml"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "[ERROR] missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi
  echo "[memory_ablation] gpu=${gpu} run=${run} mode=${MODE}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python -m sparsewm.eval.memory_ablation \
      --checkpoint "${checkpoint}" \
      --config "${config}" \
      --ablation-mode "${MODE}" \
      --output-dir "${OUT_ROOT}" \
      --seed "${SEED}" \
      --num_workers "${NUM_WORKERS}" \
      --eval_max_batches "${EVAL_MAX_BATCHES}" \
      --rollout_batch_size "${ROLLOUT_BATCH_SIZE}" \
      2>&1 | tee "${OUT_ROOT}/eval_${run}.log"
  ) &
done

wait
python -m sparsewm.eval.memory_ablation --output-dir "${OUT_ROOT}" --summarize
echo "[memory_ablation] complete: ${OUT_ROOT}/memory_ablation_summary.md"
