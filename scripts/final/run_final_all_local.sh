#!/usr/bin/env bash
set -euo pipefail

ENVS="${ENVS:-Pong Seaquest}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

for env_name in ${ENVS}; do
  echo "===== Final Stage A: ${env_name} first3 ====="
  ENV_NAME="${env_name}" bash scripts/final/run_final_group_first3.sh
  echo "===== Final Stage A: ${env_name} last4 ====="
  ENV_NAME="${env_name}" bash scripts/final/run_final_group_last4.sh
done

bash scripts/final/summarize_final.sh
