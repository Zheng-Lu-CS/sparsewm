#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
ROOT="${ROOT:-outputs/final}"
ENVS="${ENVS:-Pong Seaquest}"

python scripts/final/summarize_final.py --root "${ROOT}" --envs ${ENVS}
