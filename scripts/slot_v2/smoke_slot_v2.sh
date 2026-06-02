#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"

OUT_ROOT="${OUT_ROOT:-outputs/slot_v2_smoke}"
ABLATION_ROOT="${ABLATION_ROOT:-outputs/slot_v2_smoke_ablation}"
RUN="slot_v2_competitive_k8_dropout02_pong"
MAX_UPDATES="${MAX_UPDATES:-20}"
FEATURE_DATASET="${FEATURE_DATASET:-data/atari/Pong_slot_v2_smoke_dino.pt}"
RAW_DATASET="${RAW_DATASET:-data/atari/Pong_slot_v2_smoke.pt}"

mkdir -p "${OUT_ROOT}/${RUN}" "${ABLATION_ROOT}"

python -m sparsewm.train.train_slot_v2 \
  --config "configs/slot_v2/${RUN}.yaml" \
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

python scripts/slot_v2/summarize_slot_v2.py --root "${OUT_ROOT}" --runs "${RUN}"

rm -f "${ABLATION_ROOT}"/*.json "${ABLATION_ROOT}"/memory_ablation_summary.csv "${ABLATION_ROOT}"/memory_ablation_summary.md
python -m sparsewm.eval.memory_ablation_v2 \
  --checkpoint "${OUT_ROOT}/${RUN}/checkpoint_last.pt" \
  --config "configs/slot_v2/${RUN}.yaml" \
  --ablation-mode all \
  --output-dir "${ABLATION_ROOT}" \
  --num_workers "${NUM_WORKERS:-0}" \
  --eval_max_batches "${EVAL_MAX_BATCHES:-1}" \
  --rollout_batch_size "${ROLLOUT_BATCH_SIZE:-2}" \
  --feature_dataset_path "${FEATURE_DATASET}" \
  --raw_dataset_path "${RAW_DATASET}" \
  --synthetic_if_missing
python -m sparsewm.eval.memory_ablation_v2 --output-dir "${ABLATION_ROOT}" --summarize

echo "[slot_v2 smoke] complete: ${OUT_ROOT}"
