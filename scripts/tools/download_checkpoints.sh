#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Download ReTracker open-source checkpoints (without DINOv3 weights).

Usage:
  bash scripts/tools/download_checkpoints.sh [--model all|full|light] [--weights_dir DIR] [--force] [--no_install_gdown]

Defaults:
  --model all
  --weights_dir ./weights

Examples:
  bash scripts/tools/download_checkpoints.sh
  bash scripts/tools/download_checkpoints.sh --model full
  bash scripts/tools/download_checkpoints.sh --model light --weights_dir /path/to/weights

Notes:
  - Downloads only `*_wo_dinov3.ckpt` files.
  - If `gdown` is not installed, this script installs it automatically unless `--no_install_gdown` is set.
EOF
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="all"
WEIGHTS_DIR="${REPO_ROOT}/weights"
FORCE=0
AUTO_INSTALL_GDOWN=1
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --weights_dir)
      WEIGHTS_DIR="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --no_install_gdown)
      AUTO_INSTALL_GDOWN=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[Error] Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

MODEL="$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]')"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[Error] Python not found: ${PYTHON_BIN}" >&2
  exit 1
fi

run_net() {
  if command -v proxy >/dev/null 2>&1; then
    proxy "$@"
  else
    "$@"
  fi
}

ensure_gdown() {
  if "${PYTHON_BIN}" -c "import gdown" >/dev/null 2>&1; then
    return
  fi

  if [[ "${AUTO_INSTALL_GDOWN}" != "1" ]]; then
    echo "[Error] gdown is not installed. Install it first or remove --no_install_gdown." >&2
    exit 1
  fi

  echo "[Info] Installing gdown..."
  run_net "${PYTHON_BIN}" -m pip install gdown
}

download_one() {
  local url="$1"
  local output_path="$2"
  local label="$3"

  if [[ -f "${output_path}" && "${FORCE}" != "1" ]]; then
    echo "[Info] Skip existing ${label}: ${output_path}"
    return
  fi

  mkdir -p "$(dirname "${output_path}")"
  echo "[Info] Downloading ${label} -> ${output_path}"
  run_net "${PYTHON_BIN}" -m gdown --fuzzy "${url}" -O "${output_path}"
}

FULL_URL="https://drive.google.com/file/d/1lkjD8CdnDxwGlDQVazcQubfVIRNgNlPr/view?usp=drive_link"
LIGHT_URL="https://drive.google.com/file/d/1tlffIRQCHYTLCYbSIFqatESLmixLjlR9/view?usp=drive_link"

FULL_CKPT="${WEIGHTS_DIR}/retracker_b1.7_wo_dinov3.ckpt"
LIGHT_CKPT="${WEIGHTS_DIR}/retracker_light_b1.7_wo_dinov3.ckpt"

link_latest_aliases() {
  local standard="$1"
  local light="$2"

  if [[ -f "${standard}" ]]; then
    ln -sfn "$(basename "${standard}")" "${WEIGHTS_DIR}/retracker_latest_standard.ckpt"
    ln -sfn "$(basename "${standard}")" "${WEIGHTS_DIR}/retracker_latest.ckpt"
  fi
  if [[ -f "${light}" ]]; then
    ln -sfn "$(basename "${light}")" "${WEIGHTS_DIR}/retracker_latest_light.ckpt"
  fi
}

ensure_gdown

case "${MODEL}" in
  all|both)
    download_one "${FULL_URL}" "${FULL_CKPT}" "full wo_dinov3 checkpoint"
    download_one "${LIGHT_URL}" "${LIGHT_CKPT}" "light wo_dinov3 checkpoint"
    ;;
  full|retracker_b1.7)
    download_one "${FULL_URL}" "${FULL_CKPT}" "full wo_dinov3 checkpoint"
    ;;
  light|retracker_light_b1.7)
    download_one "${LIGHT_URL}" "${LIGHT_CKPT}" "light wo_dinov3 checkpoint"
    ;;
  *)
    echo "[Error] Invalid --model: ${MODEL} (expected: all|full|light)" >&2
    exit 1
    ;;
esac

link_latest_aliases "${FULL_CKPT}" "${LIGHT_CKPT}"

echo "[Done] Checkpoints ready in: ${WEIGHTS_DIR}"
