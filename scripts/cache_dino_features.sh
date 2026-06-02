#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

python -m sparsewm.encoders.dino_feature_cache \
  --input "${INPUT:-data/atari/Pong_random.pt}" \
  --out "${OUT:-data/atari/Pong_random_dino.pt}" \
  --model "${MODEL:-dinov2_vits14}" \
  --img_size "${IMG_SIZE:-224}" \
  --patch_downsample "${PATCH_DOWNSAMPLE:-2}" \
  --batch_size "${BATCH_SIZE:-32}" \
  ${MOCK_DINO:+--mock}
