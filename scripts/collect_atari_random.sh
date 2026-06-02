#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

python -m sparsewm.data.collect_random_atari \
  --env_id "${ENV_ID:-ALE/Pong-v5}" \
  --num_steps "${NUM_STEPS:-20000}" \
  --out "${OUT:-data/atari/Pong_random.pt}" \
  --seed "${SEED:-1}"
