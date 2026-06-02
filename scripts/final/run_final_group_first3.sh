#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"

ENV_NAME="${ENV_NAME:-Pong}"
ENV_ID="${ENV_ID:-ALE/${ENV_NAME}-v5}"
FEATURE_DATASET="${FEATURE_DATASET:-data/atari/${ENV_NAME}_random_dino.pt}"
RAW_DATASET="${RAW_DATASET:-data/atari/${ENV_NAME}_random.pt}"
OUT_ROOT="${OUT_ROOT:-outputs/final/${ENV_NAME}}"
MAX_UPDATES="${MAX_UPDATES:-2000}"
RESUME_FLAG="${RESUME_FLAG:-1}"
GPU_IDS=(${GPU_IDS:-0 1 2})
RUNS=(cls_only full_history structural_only)

mkdir -p "${OUT_ROOT}"
if [[ ! -f "${FEATURE_DATASET}" ]]; then
  echo "[ERROR] missing feature cache: ${FEATURE_DATASET}" >&2
  exit 1
fi

for i in "${!RUNS[@]}"; do
  run="${RUNS[$i]}"
  gpu="${GPU_IDS[$i]}"
  run_dir="${OUT_ROOT}/${run}"
  mkdir -p "${run_dir}"
  extra=()
  if [[ "${RESUME_FLAG}" == "1" && -f "${run_dir}/checkpoint_last.pt" ]]; then
    extra+=(--resume)
  fi
  [[ -n "${BATCH_SIZE:-}" ]] && extra+=(--batch_size "${BATCH_SIZE}")
  if [[ -z "${BATCH_SIZE:-}" && "${run}" == "full_history" ]]; then
    extra+=(--batch_size "${FULL_HISTORY_BATCH_SIZE:-64}")
  fi
  if [[ "${run}" == "full_history" ]]; then
    extra+=(--grad_accum_steps "${FULL_HISTORY_GRAD_ACCUM_STEPS:-4}")
  elif [[ -n "${GRAD_ACCUM_STEPS:-}" ]]; then
    extra+=(--grad_accum_steps "${GRAD_ACCUM_STEPS}")
  fi
  [[ -n "${NUM_WORKERS:-}" ]] && extra+=(--num_workers "${NUM_WORKERS}")
  [[ -n "${LOG_EVERY:-}" ]] && extra+=(--log_every "${LOG_EVERY}")
  [[ -n "${EVAL_EVERY:-}" ]] && extra+=(--eval_every "${EVAL_EVERY}")
  [[ -n "${SAVE_EVERY:-}" ]] && extra+=(--save_every "${SAVE_EVERY}")
  [[ -n "${EVAL_MAX_BATCHES:-}" ]] && extra+=(--eval_max_batches "${EVAL_MAX_BATCHES}")
  [[ -n "${ROLLOUT_BATCH_SIZE:-}" ]] && extra+=(--rollout_batch_size "${ROLLOUT_BATCH_SIZE}")
  [[ "${DISABLE_VISUALIZATION:-0}" == "1" ]] && extra+=(--disable_visualization)
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    python -m sparsewm.train.train_wm \
      --config "configs/final/final_${run}.yaml" \
      --max_updates "${MAX_UPDATES}" \
      --run_dir "${run_dir}" \
      --feature_dataset_path "${FEATURE_DATASET}" \
      --raw_dataset_path "${RAW_DATASET}" \
      --env_id "${ENV_ID}" \
      "${extra[@]}" 2>&1 | tee "${OUT_ROOT}/train_${run}.log"
  ) &
done

wait
ROOT="outputs/final" ENVS="${ENV_NAME}" bash scripts/final/summarize_final.sh
