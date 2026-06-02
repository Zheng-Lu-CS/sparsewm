#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
ENVS="${ENVS:-Pong Seaquest}"
NUM_STEPS="${NUM_STEPS:-20000}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-32}"

for env_name in ${ENVS}; do
  raw="data/atari/${env_name}_random.pt"
  feat="data/atari/${env_name}_random_dino.pt"
  env_id="ALE/${env_name}-v5"
  if [[ ! -f "${raw}" || "${FORCE_RECOLLECT:-0}" == "1" ]]; then
    ENV_ID="${env_id}" NUM_STEPS="${NUM_STEPS}" OUT="${raw}" bash scripts/collect_atari_random.sh
  fi
  if [[ ! -f "${feat}" || "${FORCE_RECACHE:-0}" == "1" ]]; then
    INPUT="${raw}" OUT="${feat}" BATCH_SIZE="${DINO_BATCH_SIZE}" bash scripts/cache_dino_features.sh
  fi
done
