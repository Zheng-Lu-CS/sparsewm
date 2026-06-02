#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARSEWM_DIR="${SPARSEWM_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PROJECT_DIR="${PROJECT_DIR:-${SPARSEWM_DIR}}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-zhenglu_sparsewm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
REQ_FILE="${REQ_FILE:-${SPARSEWM_DIR}/requirements-sparsewm.txt}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
CUDA_TAG="${CUDA_TAG:-cu124}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/${CUDA_TAG}}"
TORCH_VERSION="${TORCH_VERSION:-2.4.1+cu124}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.19.1+cu124}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.4.1+cu124}"
CONDA_SH="${CONDA_SH:-}"
MINICONDA_DIR="${MINICONDA_DIR:-${HOME}/miniconda3}"
INSTALL_ATARI_ROMS="${INSTALL_ATARI_ROMS:-1}"
INSTALL_APT="${INSTALL_APT:-1}"
FORCE_RECREATE_ENV="${FORCE_RECREATE_ENV:-0}"
SKIP_DINO_DOWNLOAD_TEST="${SKIP_DINO_DOWNLOAD_TEST:-0}"
REPORT_DIR="${SPARSEWM_DIR}/reports"
CHECK_LOG="${REPORT_DIR}/environment_check.log"
REPORT_FILE="${REPORT_DIR}/environment_report.md"

log() { printf '[SparseWM env] %s\n' "$*"; }
warn() { printf '[SparseWM env][WARN] %s\n' "$*" >&2; }
die() { printf '[SparseWM env][ERROR] %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage:
  bash scripts/sparsewm_env.sh setup
  bash scripts/sparsewm_env.sh check
  bash scripts/sparsewm_env.sh smoke
  bash scripts/sparsewm_env.sh rebuild
  bash scripts/sparsewm_env.sh clean-cache

Common overrides:
  CONDA_ENV_NAME=zhenglu_sparsewm FORCE_RECREATE_ENV=1 bash scripts/sparsewm_env.sh rebuild
  SKIP_DINO_DOWNLOAD_TEST=1 bash scripts/sparsewm_env.sh check
EOF
}

find_conda_sh() {
  local candidates=()
  [[ -n "${CONDA_SH}" ]] && candidates+=("${CONDA_SH}")
  candidates+=(
    "${HOME}/miniconda3/etc/profile.d/conda.sh"
    "${HOME}/anaconda3/etc/profile.d/conda.sh"
    "/data/share/hxd/miniconda3/etc/profile.d/conda.sh"
    "/opt/conda/etc/profile.d/conda.sh"
  )
  for path in "${candidates[@]}"; do
    if [[ -f "${path}" ]]; then
      printf '%s\n' "${path}"
      return 0
    fi
  done
  return 1
}

install_miniconda() {
  mkdir -p "$(dirname "${MINICONDA_DIR}")"
  local installer="/tmp/miniconda-${USER:-user}-$$.sh"
  local url="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
  log "conda.sh not found; installing Miniconda into ${MINICONDA_DIR}"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "${url}" -o "${installer}" || die "Failed to download Miniconda from ${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "${url}" -O "${installer}" || die "Failed to download Miniconda from ${url}"
  else
    die "Neither curl nor wget is available for Miniconda download"
  fi
  bash "${installer}" -b -p "${MINICONDA_DIR}" || die "Miniconda installer failed"
  rm -f "${installer}"
}

source_conda() {
  local conda_file
  if ! conda_file="$(find_conda_sh)"; then
    install_miniconda
    conda_file="${MINICONDA_DIR}/etc/profile.d/conda.sh"
  fi
  [[ -f "${conda_file}" ]] || die "conda.sh still missing after install attempt: ${conda_file}"
  # shellcheck source=/dev/null
  source "${conda_file}"
}

env_exists() {
  conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV_NAME}"
}

activate_env() {
  source_conda
  if ! env_exists; then
    die "Conda env ${CONDA_ENV_NAME} does not exist. Run setup first."
  fi
  conda activate "${CONDA_ENV_NAME}"
  set_runtime_env
}

apt_install() {
  [[ "${INSTALL_APT}" == "1" ]] || { log "INSTALL_APT=0; skipping apt packages"; return 0; }
  if ! command -v apt-get >/dev/null 2>&1; then
    warn "apt-get not found; skipping system packages"
    return 0
  fi
  local apt_cmd=()
  if [[ "$(id -u)" == "0" ]]; then
    apt_cmd=(apt-get)
  elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    apt_cmd=(sudo apt-get)
  else
    warn "No root/sudo privilege; skipping apt packages"
    return 0
  fi
  local packages=(
    gcc bison build-essential cmake curl flex git libbz2-dev ninja-build wget tmux
    ffmpeg libsm6 libxext6 libxrender1 libglib2.0-0 libgl1 libegl1 libgles2
    libosmesa6 mesa-utils iproute2 procps
  )
  DEBIAN_FRONTEND=noninteractive "${apt_cmd[@]}" update || warn "apt-get update failed"
  DEBIAN_FRONTEND=noninteractive "${apt_cmd[@]}" install -y "${packages[@]}" || warn "apt-get install failed"
}

set_runtime_env() {
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
  export TORCH_HOME="${TORCH_HOME:-${SPARSEWM_DIR}/.cache/torch}"
  export HF_HOME="${HF_HOME:-${SPARSEWM_DIR}/.cache/huggingface}"
  export PYTHONPATH="${SPARSEWM_DIR}/src:${PYTHONPATH:-}"
}

create_dirs() {
  mkdir -p \
    "${SPARSEWM_DIR}/data/atari" \
    "${SPARSEWM_DIR}/outputs" \
    "${SPARSEWM_DIR}/reports" \
    "${SPARSEWM_DIR}/.cache/torch" \
    "${SPARSEWM_DIR}/.cache/hub" \
    "${SPARSEWM_DIR}/.cache/huggingface"
}

setup_env() {
  cd "${PROJECT_DIR}"
  create_dirs
  apt_install
  source_conda
  if [[ "${FORCE_RECREATE_ENV}" == "1" ]]; then
    log "FORCE_RECREATE_ENV=1; removing ${CONDA_ENV_NAME} if present"
    conda env remove -n "${CONDA_ENV_NAME}" -y || true
  fi
  if ! env_exists; then
    log "Creating conda env ${CONDA_ENV_NAME} with Python ${PYTHON_VERSION}"
    conda create -y -n "${CONDA_ENV_NAME}" "python=${PYTHON_VERSION}"
  else
    log "Reusing existing conda env ${CONDA_ENV_NAME}"
  fi
  conda activate "${CONDA_ENV_NAME}"
  set_runtime_env
  python -m pip install --upgrade pip setuptools wheel
  pip config set global.index-url "${PIP_INDEX_URL}" || true
  log "Installing PyTorch from ${PYTORCH_INDEX_URL}"
  python -m pip install --index-url "${PYTORCH_INDEX_URL}" \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}"
  [[ -f "${REQ_FILE}" ]] || die "requirements file missing: ${REQ_FILE}"
  python -m pip install -r "${REQ_FILE}"
  if [[ -f "${SPARSEWM_DIR}/pyproject.toml" || -f "${SPARSEWM_DIR}/setup.py" ]]; then
    python -m pip install -e "${SPARSEWM_DIR}" --no-deps
  else
    warn "No pyproject.toml/setup.py found; using PYTHONPATH=${SPARSEWM_DIR}/src"
  fi
  if [[ "${INSTALL_ATARI_ROMS}" == "1" ]]; then
    python -m pip install "AutoROM.accept-rom-license==0.6.1" || true
    AutoROM --accept-license || python -m AutoROM --accept-license || warn "AutoROM failed; run AutoROM --accept-license manually"
  fi
  verify_env
}

print_system_info() {
  log "System information"
  uname -a || true
  [[ -f /etc/os-release ]] && cat /etc/os-release || true
  gcc --version | head -n 2 || true
  ffmpeg -version | head -n 2 || true
  nvidia-smi || true
  command -v nvcc >/dev/null 2>&1 && nvcc --version || true
  df -h || true
}

check_torch() {
  python - <<'PY'
import sys
import torch
import torchvision
print("python:", sys.version)
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("torch.cuda.is_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    print("cuda matmul mean:", float(y.mean().detach().cpu()))
else:
    raise SystemExit("CUDA is not available to torch")
PY
}

check_dino() {
  if [[ "${SKIP_DINO_DOWNLOAD_TEST}" == "1" ]]; then
    log "SKIP_DINO_DOWNLOAD_TEST=1; skipping torch.hub DINO download test"
    return 77
  fi
  python - <<'PY'
import torch
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
try:
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval()
    with torch.no_grad():
        out = model.forward_features(torch.zeros(1, 3, 224, 224))
    patches = out["x_norm_patchtokens"] if isinstance(out, dict) else out
    print("DINOv2 patch tokens shape:", tuple(patches.shape))
except Exception as exc:
    print("[WARN] DINOv2 torch.hub load failed:", repr(exc))
    print("[WARN] This usually means GitHub/weight download is unavailable.")
    print("[WARN] Pre-download DINOv2 weights, set TORCH_HOME to an existing cache, or rerun with SKIP_DINO_DOWNLOAD_TEST=1.")
    raise SystemExit(2)
PY
}

check_atari() {
  python - <<'PY'
import gymnasium as gym
import ale_py
if hasattr(gym, "register_envs"):
    gym.register_envs(ale_py)
try:
    env = gym.make("ALE/Pong-v5", render_mode="rgb_array")
except Exception as exc:
    print("[WARN] ALE/Pong-v5 failed:", repr(exc))
    print("[WARN] Trying PongNoFrameskip-v4 fallback.")
    env = gym.make("PongNoFrameskip-v4", render_mode="rgb_array")
obs, info = env.reset()
a = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(a)
frame = env.render()
print("Atari obs shape:", getattr(obs, "shape", None))
print("Atari frame shape:", getattr(frame, "shape", None))
print("Atari action space:", env.action_space)
env.close()
PY
}

check_sparsewm_import() {
  python - <<'PY'
import sparsewm
from sparsewm.encoders.dino_encoder import DinoV2PatchEncoder
from sparsewm.models.selector import QuotaSelector
print("sparsewm import OK:", sparsewm.__version__)
print("classes:", DinoV2PatchEncoder.__name__, QuotaSelector.__name__)
PY
}

write_environment_report() {
  local torch_status="$1"
  local dino_status="$2"
  local atari_status="$3"
  local import_status="$4"
  local pytest_status="$5"
  local host os user gpu driver torch_cuda pyver
  host="$(hostname 2>/dev/null || echo unknown)"
  os="$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-unknown}" || echo unknown)"
  user="$(id -un 2>/dev/null || whoami 2>/dev/null || echo unknown)"
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
  pyver="$(python --version 2>&1 || echo unknown)"
  torch_cuda="$(python - <<'PY' 2>/dev/null || true
try:
    import torch
    print(f"{torch.__version__}, cuda={torch.version.cuda}, available={torch.cuda.is_available()}")
except Exception as exc:
    print(f"torch unavailable: {exc}")
PY
)"
  {
    cat <<EOF
# SparseWM Environment Report

## 1. Server summary
- hostname: ${host}
- OS: ${os}
- user: ${user}
- project dir: ${PROJECT_DIR}
- sparseWM dir: ${SPARSEWM_DIR}
- conda env: ${CONDA_ENV_NAME}
- python version: ${pyver}
- GPU: ${gpu}
- driver: ${driver}
- CUDA visible from torch: ${torch_cuda}

## 2. Installation decisions
- A new conda environment, \`${CONDA_ENV_NAME}\`, is used instead of \`zhenglu_simulus\` to avoid dependency pollution across Simulus and SparseWM.
- Python ${PYTHON_VERSION} is selected for RL/Gymnasium/Atari package compatibility.
- PyTorch ${TORCH_VERSION}, torchvision ${TORCHVISION_VERSION}, and torchaudio ${TORCHAUDIO_VERSION} are installed from ${PYTORCH_INDEX_URL}.
- numpy is pinned to 1.24.2 to avoid NumPy 2.x breakage in older RL/Atari packages.
- DINOv2 is loaded through torch.hub and cached under TORCH_HOME.
- AutoROM is installed to make Gymnasium Atari ROM setup reproducible.
- opencv-python-headless is used to avoid server GUI/OpenGL conflicts while preserving visualization writes.

## 3. Installed packages

\`\`\`text
EOF
    pip freeze | sed -n '1,160p' || true
    cat <<EOF
\`\`\`

## 4. Checks
- torch cuda: ${torch_status}
- DINOv2 load: ${dino_status}
- Atari env: ${atari_status}
- sparseWM import: ${import_status}
- pytest: ${pytest_status}

Full check output is saved in \`${CHECK_LOG}\`.

## 5. Known risks
- If the server driver does not support the CUDA 12.4 wheel, torch CUDA may be unavailable.
- If GitHub cannot be reached, torch.hub DINOv2 download will fail; pre-cache weights or set TORCH_HOME to an existing cache.
- DINOv2 weights are large, so first download can be slow.
- AutoROM may fail under network restrictions; run \`AutoROM --accept-license\` manually if needed.
- NumPy 2.x can break RL/Atari dependencies, so SparseWM pins numpy to 1.24.2.
- OpenCV GUI dependencies can conflict on servers, so the requirements prefer headless OpenCV.
- SparseWM Stage A expects cached DINO features; extracting DINO online during training is very slow.
- Multiple repos share the workspace, so SparseWM scripts put \`${SPARSEWM_DIR}/src\` first in PYTHONPATH.
- Do not pip install directly into the base environment.

## 6. How to run

\`\`\`bash
cd /path/to/sparseWM
bash scripts/sparsewm_env.sh setup
bash scripts/sparsewm_env.sh check
bash scripts/sparsewm_env.sh smoke
bash scripts/sparsewm_env.sh rebuild

CONDA_ENV_NAME=zhenglu_sparsewm FORCE_RECREATE_ENV=1 bash scripts/sparsewm_env.sh rebuild
SKIP_DINO_DOWNLOAD_TEST=1 bash scripts/sparsewm_env.sh check
\`\`\`
EOF
  } > "${REPORT_FILE}"
  log "Wrote ${REPORT_FILE}"
}

verify_env() {
  cd "${PROJECT_DIR}"
  create_dirs
  set_runtime_env
  print_system_info
  log "Python information"
  python --version
  pip --version
  which python || true
  which pip || true

  local torch_status="failed" dino_status="failed" atari_status="failed" import_status="failed" pytest_status="failed"
  if check_torch; then torch_status="OK"; else warn "torch/CUDA check failed"; fi
  if check_dino; then dino_status="OK"; else
    code=$?
    if [[ "${code}" == "77" ]]; then dino_status="skipped"; else dino_status="failed"; fi
  fi
  if check_atari; then atari_status="OK"; else
    warn "Atari env check failed. Try AutoROM --accept-license or pip install 'gymnasium[accept-rom-license]'."
  fi
  if check_sparsewm_import; then import_status="OK"; else warn "sparseWM import failed"; fi

  if [[ -d "${SPARSEWM_DIR}/tests" ]]; then
    if pytest -q "${SPARSEWM_DIR}/tests" -x; then pytest_status="OK"; else pytest_status="failed"; fi
  else
    pytest_status="skipped"
  fi
  write_environment_report "${torch_status}" "${dino_status}" "${atari_status}" "${import_status}" "${pytest_status}"

  [[ "${torch_status}" == "OK" ]] || die "torch/CUDA check failed"
  [[ "${import_status}" == "OK" ]] || die "sparseWM import failed"
  [[ "${pytest_status}" == "OK" || "${pytest_status}" == "skipped" ]] || die "pytest failed"
}

smoke() {
  cd "${PROJECT_DIR}"
  activate_env
  create_dirs
  pytest -q "${SPARSEWM_DIR}/tests" -x
  python -m sparsewm.data.collect_random_atari \
    --env_id ALE/Pong-v5 \
    --num_steps 200 \
    --out data/atari/Pong_smoke.pt \
    --seed 1

  local cache_args=()
  if [[ "${SKIP_DINO_DOWNLOAD_TEST}" == "1" ]]; then
    cache_args+=(--mock)
    warn "SKIP_DINO_DOWNLOAD_TEST=1; smoke cache will use mock DINO features"
  fi
  if ! python -m sparsewm.encoders.dino_feature_cache \
      --input data/atari/Pong_smoke.pt \
      --out data/atari/Pong_smoke_dino.pt \
      --model dinov2_vits14 \
      --img_size 224 \
      --patch_downsample 2 \
      --batch_size 8 \
      "${cache_args[@]}"; then
    warn "Real DINO cache failed; retrying smoke cache with --mock so Stage A train path can still be tested"
    python -m sparsewm.encoders.dino_feature_cache \
      --input data/atari/Pong_smoke.pt \
      --out data/atari/Pong_smoke_dino.pt \
      --model dinov2_vits14 \
      --img_size 224 \
      --patch_downsample 2 \
      --batch_size 8 \
      --mock
  fi

  python -m sparsewm.train.train_wm \
    --config configs/sparsewm_smoke.yaml \
    --max_updates 2

  local latest
  latest="$(find "${SPARSEWM_DIR}/outputs" -maxdepth 1 -type d -name 'wm-*' -printf '%T@ %p\n' | sort -nr | awk 'NR==1{print $2}')"
  [[ -n "${latest}" ]] || die "No smoke output directory found"
  [[ -f "${latest}/checkpoint_last.pt" ]] || die "Smoke checkpoint missing in ${latest}"
  [[ -f "${latest}/train.log" ]] || die "Smoke train.log missing in ${latest}"
  [[ -f "${latest}/selected_update0000.npz" ]] || die "Smoke selected indices missing in ${latest}"
  log "Smoke completed: ${latest}"
}

clean_cache() {
  rm -rf "${SPARSEWM_DIR}/.cache/hub" "${SPARSEWM_DIR}/.cache/torch/hub" "${SPARSEWM_DIR}/.pytest_cache"
  log "Cleaned SparseWM cache directories"
}

main() {
  local cmd="${1:-}"
  case "${cmd}" in
    setup)
      setup_env
      ;;
    check)
      create_dirs
      exec > >(tee "${CHECK_LOG}") 2>&1
      activate_env
      verify_env
      ;;
    smoke)
      smoke
      ;;
    rebuild)
      FORCE_RECREATE_ENV=1
      setup_env
      ;;
    clean-cache)
      clean_cache
      ;;
    -h|--help|help|"")
      usage
      ;;
    *)
      usage
      die "Unknown command: ${cmd}"
      ;;
  esac
}

main "$@"
