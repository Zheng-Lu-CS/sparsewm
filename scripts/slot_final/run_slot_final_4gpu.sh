#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT_ROOT="${OUT_ROOT:-outputs/slot_final}"
MAX_UPDATES="${MAX_UPDATES:-2000}"
RESUME_FLAG="${RESUME_FLAG:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-200}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-4}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"
BATCH_SIZE="${BATCH_SIZE:-256}"
GPU_IDS=(${GPU_IDS:-0 1 2 3})
RUNS=(
  slot_final_latent_memory_pong
  slot_final_structural_prior_latent_memory_pong
  slot_final_latent_memory_seaquest
  slot_final_structural_prior_latent_memory_seaquest
)

mkdir -p "${OUT_ROOT}"
nvidia-smi || true

launch_one() {
  local run="$1"
  local gpu="$2"
  local env_name="Pong"
  if [[ "${run}" == *"seaquest" ]]; then
    env_name="Seaquest"
  fi
  local env_id="ALE/${env_name}-v5"
  local feature_dataset="data/atari/${env_name}_random_dino.pt"
  local raw_dataset="data/atari/${env_name}_random.pt"
  local run_dir="${OUT_ROOT}/${run}"
  local extra=()
  [[ -f "${feature_dataset}" ]] || { echo "[ERROR] missing feature cache: ${feature_dataset}" >&2; exit 1; }
  if [[ "${RESUME_FLAG}" == "1" && -f "${run_dir}/checkpoint_last.pt" ]]; then
    extra+=(--resume)
  fi
  mkdir -p "${run_dir}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python -m sparsewm.train.train_slot_final \
      --config "configs/slot_final/${run}.yaml" \
      --max_updates "${MAX_UPDATES}" \
      --run_dir "${run_dir}" \
      --feature_dataset_path "${feature_dataset}" \
      --raw_dataset_path "${raw_dataset}" \
      --env_id "${env_id}" \
      --batch_size "${BATCH_SIZE}" \
      --num_workers "${NUM_WORKERS}" \
      --log_every "${LOG_EVERY}" \
      --eval_every "${EVAL_EVERY}" \
      --save_every "${SAVE_EVERY}" \
      --eval_max_batches "${EVAL_MAX_BATCHES}" \
      --rollout_batch_size "${ROLLOUT_BATCH_SIZE}" \
      "${extra[@]}" \
      2>&1 | tee "${OUT_ROOT}/train_${run}.log"
  ) &
}

for i in "${!RUNS[@]}"; do
  run="${RUNS[$i]}"
  gpu="${GPU_IDS[$i]}"
  echo "[slot_final] gpu=${gpu} run=${run}"
  launch_one "${run}" "${gpu}"
done

wait
ROOT="${OUT_ROOT}" bash scripts/slot_final/summarize_slot_final.sh
echo "[slot_final] complete: ${OUT_ROOT}/slot_final_report.md"
