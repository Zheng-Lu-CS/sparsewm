#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ENVS="${ENVS:-Pong Seaquest}"
GPU_IDS=(${GPU_IDS:-0 1 2 3})
RUNS=(cls_only full_history structural_only random_k structural_random_k structural_random_k_fixed_indices_rollout current_only)
OUT_ROOT="${OUT_ROOT:-outputs/final}"
MAX_UPDATES="${MAX_UPDATES:-2000}"
RESUME_FLAG="${RESUME_FLAG:-1}"
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-256}"
FULL_HISTORY_BATCH_SIZE="${FULL_HISTORY_BATCH_SIZE:-64}"
FULL_HISTORY_GRAD_ACCUM_STEPS="${FULL_HISTORY_GRAD_ACCUM_STEPS:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-200}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-4}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"
DISABLE_VISUALIZATION="${DISABLE_VISUALIZATION:-1}"
PREPARE_DATA="${PREPARE_DATA:-0}"

mkdir -p "${OUT_ROOT}"
nvidia-smi || true

if [[ "${PREPARE_DATA}" == "1" ]]; then
  ENVS="${ENVS}" bash scripts/final/prepare_final_data.sh
fi

launch_one() {
  local env_name="$1"
  local run="$2"
  local gpu="$3"
  local env_id="ALE/${env_name}-v5"
  local feature_dataset="data/atari/${env_name}_random_dino.pt"
  local raw_dataset="data/atari/${env_name}_random.pt"
  local run_dir="${OUT_ROOT}/${env_name}/${run}"
  local batch_size="${DEFAULT_BATCH_SIZE}"
  local grad_accum=1
  local extra=()
  if [[ "${run}" == "full_history" ]]; then
    batch_size="${FULL_HISTORY_BATCH_SIZE}"
    grad_accum="${FULL_HISTORY_GRAD_ACCUM_STEPS}"
  fi
  if [[ "${RESUME_FLAG}" == "1" && -f "${run_dir}/checkpoint_last.pt" ]]; then
    extra+=(--resume)
  fi
  if [[ "${DISABLE_VISUALIZATION}" == "1" ]]; then
    extra+=(--disable_visualization)
  fi
  [[ -f "${feature_dataset}" ]] || { echo "[ERROR] missing feature cache: ${feature_dataset}" >&2; exit 1; }
  mkdir -p "${run_dir}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python -m sparsewm.train.train_wm \
      --config "configs/final/final_${run}.yaml" \
      --max_updates "${MAX_UPDATES}" \
      --run_dir "${run_dir}" \
      --feature_dataset_path "${feature_dataset}" \
      --raw_dataset_path "${raw_dataset}" \
      --env_id "${env_id}" \
      --batch_size "${batch_size}" \
      --grad_accum_steps "${grad_accum}" \
      --num_workers "${NUM_WORKERS}" \
      --log_every "${LOG_EVERY}" \
      --eval_every "${EVAL_EVERY}" \
      --save_every "${SAVE_EVERY}" \
      --eval_max_batches "${EVAL_MAX_BATCHES}" \
      --rollout_batch_size "${ROLLOUT_BATCH_SIZE}" \
      "${extra[@]}" \
      2>&1 | tee "${OUT_ROOT}/${env_name}/train_${run}.log"
  ) &
}

for env_name in ${ENVS}; do
  mkdir -p "${OUT_ROOT}/${env_name}"
  i=0
  for run in "${RUNS[@]}"; do
    gpu="${GPU_IDS[$((i % ${#GPU_IDS[@]}))]}"
    echo "[final] env=${env_name} run=${run} gpu=${gpu}"
    launch_one "${env_name}" "${run}" "${gpu}"
    i=$((i + 1))
    if (( i % ${#GPU_IDS[@]} == 0 )); then
      wait
    fi
  done
  wait
done

ROOT="${OUT_ROOT}" ENVS="${ENVS}" bash scripts/final/summarize_final.sh
echo "[final] complete: ${OUT_ROOT}/final_stageA_report.md"
