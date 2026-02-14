#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

usage() {
  cat <<'EOF'
Install ReTracker demo dependency profiles.

Usage:
  bash scripts/tools/install_demo_deps.sh [profile ...]

Profiles:
  common         Most runnable demos (tracking/streaming/multiview/pair_matching)
  eval           Evaluation CLI dependencies
  train          Training dependencies
  vipe3d         VIPE 3D extras (OpenEXR)
  interactive_ui Optional UI add-ons (Gradio)

Examples:
  bash scripts/tools/install_demo_deps.sh
  bash scripts/tools/install_demo_deps.sh common eval
  bash scripts/tools/install_demo_deps.sh train
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if ! command -v python >/dev/null 2>&1; then
  echo "[ERROR] python not found in PATH" >&2
  exit 1
fi

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[ERROR] PyTorch is not installed in current env." >&2
  echo "        Install PyTorch first (CUDA/CPU as needed), then re-run this script." >&2
  exit 1
fi

if [[ "$#" -eq 0 ]]; then
  profiles=("common")
else
  profiles=("$@")
fi

for profile in "${profiles[@]}"; do
  req_file="requirements/demos/${profile}.txt"
  if [[ ! -f "${req_file}" ]]; then
    echo "[ERROR] Unknown profile: ${profile}" >&2
    echo "        Expected file: ${req_file}" >&2
    usage
    exit 1
  fi
  echo "[install] ${req_file}"
  python -m pip install -r "${req_file}"
done

echo "[done] Installed profiles: ${profiles[*]}"
