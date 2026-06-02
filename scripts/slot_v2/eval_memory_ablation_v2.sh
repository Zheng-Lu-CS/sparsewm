#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"

OUT_ROOT="${OUT_ROOT:-outputs/slot_v2_ablation}"
SLOT_ROOT="${SLOT_ROOT:-outputs/slot_v2}"
GPU_IDS=(${GPU_IDS:-0 1 2 3})
MODE="${MODE:-all}"
SEED="${SEED:-1}"
TIME_SHIFT="${TIME_SHIFT:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-4}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"

RUNS=(
  slot_v2_competitive_k8_dropout02_pong
  slot_v2_competitive_k8_dropout04_pong
  slot_v2_competitive_k8_dropout02_seaquest
  slot_v2_competitive_k8_dropout04_seaquest
)

mkdir -p "${OUT_ROOT}"
rm -f "${OUT_ROOT}"/*.json "${OUT_ROOT}"/memory_ablation_summary.csv "${OUT_ROOT}"/memory_ablation_summary.md
nvidia-smi || true

for i in "${!RUNS[@]}"; do
  run="${RUNS[$i]}"
  gpu="${GPU_IDS[$i]}"
  checkpoint="${SLOT_ROOT}/${run}/checkpoint_last.pt"
  config="configs/slot_v2/${run}.yaml"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "[ERROR] missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi
  echo "[slot_v2_ablation] gpu=${gpu} run=${run} mode=${MODE}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python -m sparsewm.eval.memory_ablation_v2 \
      --checkpoint "${checkpoint}" \
      --config "${config}" \
      --ablation-mode "${MODE}" \
      --output-dir "${OUT_ROOT}" \
      --seed "${SEED}" \
      --time-shift "${TIME_SHIFT}" \
      --num_workers "${NUM_WORKERS}" \
      --eval_max_batches "${EVAL_MAX_BATCHES}" \
      --rollout_batch_size "${ROLLOUT_BATCH_SIZE}" \
      2>&1 | tee "${OUT_ROOT}/eval_${run}.log"
  ) &
done

wait
python -m sparsewm.eval.memory_ablation_v2 --output-dir "${OUT_ROOT}" --summarize
echo "[slot_v2_ablation] complete: ${OUT_ROOT}/memory_ablation_summary.md"
