#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash third_party/extensions/samv2/setup_env.sh [--help]

Create a dedicated conda env for SAM2 + ReTracker:
  - clones `retracker_env` -> `samv2_retracker_env`
  - installs `retracker[apps]` editable
  - installs SAM2 editable from vendor checkout

Notes:
  - This machine requires `CONDA_OVERRIDE_CUDA=12.1` for conda CUDA probing.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

export CONDA_NO_PLUGINS=true
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXT_DIR="${ROOT_DIR}/third_party/extensions/samv2"
SAM2_DIR="${EXT_DIR}/vendor/sam2"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found in PATH." >&2
  exit 1
fi

if [[ ! -d "${SAM2_DIR}" ]]; then
  echo "[ERROR] SAM2 vendor repo not found at: ${SAM2_DIR}" >&2
  echo "[Hint] Run:" >&2
  echo "  bash ${EXT_DIR}/setup.sh" >&2
  exit 1
fi

CONDA="conda"
if command -v proxy >/dev/null 2>&1; then
  echo "[Info] Using proxy wrapper for conda/pip downloads."
  CONDA="proxy conda"
fi

SAM2_ENV="${SAM2_ENV:-samv2_retracker_env}"
BASE_ENV="${BASE_ENV:-retracker_env}"

env_exists() {
  local name="$1"
  set +e
  conda run -n "${name}" python -c 'import sys; print(sys.executable)' >/dev/null 2>&1
  local rc=$?
  set -e
  return "${rc}"
}

if ! env_exists "${BASE_ENV}"; then
  echo "[ERROR] Base env not found: ${BASE_ENV}" >&2
  echo "[Hint] Create it first (see README.md):" >&2
  echo "  conda env create -f environment.yaml" >&2
  exit 1
fi

echo "[Info] Creating env: ${SAM2_ENV} (clone of ${BASE_ENV})"
if env_exists "${SAM2_ENV}"; then
  echo "[Info] Env already exists: ${SAM2_ENV} (skip clone)"
else
  ${CONDA} create -n "${SAM2_ENV}" --clone "${BASE_ENV}" -y
fi

echo "[Info] Upgrading pip in ${SAM2_ENV}"
${CONDA} run -n "${SAM2_ENV}" python -m pip install -U pip

echo "[Info] Installing ReTracker (editable) with apps extras in ${SAM2_ENV}"
${CONDA} run -n "${SAM2_ENV}" python -m pip install -e "${ROOT_DIR}[apps]"

echo "[Info] Installing SAM2 (editable) in ${SAM2_ENV}"
${CONDA} run -n "${SAM2_ENV}" python -m pip install -e "${SAM2_DIR}"

echo "[Done] Env ready: ${SAM2_ENV}"
echo "[Next] Run smoke test:"
echo "  export CONDA_OVERRIDE_CUDA=12.1"
echo "  conda run -n ${SAM2_ENV} python ${EXT_DIR}/smoke_test.py"
