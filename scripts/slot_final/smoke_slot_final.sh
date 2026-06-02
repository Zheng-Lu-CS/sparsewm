#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"

OUT_ROOT="${OUT_ROOT:-outputs/slot_final_smoke}"
RUN="slot_final_latent_memory_pong"
MAX_UPDATES="${MAX_UPDATES:-20}"
FEATURE_DATASET="${FEATURE_DATASET:-data/atari/Pong_slot_smoke_dino.pt}"
RAW_DATASET="${RAW_DATASET:-data/atari/Pong_slot_smoke.pt}"

mkdir -p "${OUT_ROOT}/${RUN}"

python -m sparsewm.train.train_slot_final \
  --config "configs/slot_final/${RUN}.yaml" \
  --max_updates "${MAX_UPDATES}" \
  --run_dir "${OUT_ROOT}/${RUN}" \
  --feature_dataset_path "${FEATURE_DATASET}" \
  --raw_dataset_path "${RAW_DATASET}" \
  --env_id ALE/Pong-v5 \
  --batch_size "${BATCH_SIZE:-4}" \
  --num_workers "${NUM_WORKERS:-0}" \
  --log_every "${LOG_EVERY:-5}" \
  --eval_every "${EVAL_EVERY:-10}" \
  --save_every "${SAVE_EVERY:-20}" \
  --eval_max_batches "${EVAL_MAX_BATCHES:-1}" \
  --rollout_batch_size "${ROLLOUT_BATCH_SIZE:-2}" \
  --synthetic_if_missing \
  2>&1 | tee "${OUT_ROOT}/train_${RUN}.log"

ROOT="${OUT_ROOT}" python scripts/slot_final/summarize_slot_final.py --root "${OUT_ROOT}" --runs "${RUN}"
echo "[slot_final smoke] complete: ${OUT_ROOT}"
