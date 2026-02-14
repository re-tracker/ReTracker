#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash third_party/extensions/samv2/setup.sh [--help]

Clone Meta SAM2 (video segment anything) into:
  third_party/extensions/samv2/vendor/sam2

Environment variables:
  SAM2_REPO_URL   Upstream git URL (default: https://github.com/facebookresearch/sam2)
  SAM2_COMMIT     Optional pinned commit hash (default: empty = keep default branch)
  SAM2_CKPT_URL   Optional: download a checkpoint into weights/sam2/
  SAM2_CKPT_NAME  Optional: output filename (default: basename of SAM2_CKPT_URL)
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXT_DIR="${ROOT_DIR}/third_party/extensions/samv2"
VENDOR_DIR="${EXT_DIR}/vendor"
SAM2_DIR="${VENDOR_DIR}/sam2"
WEIGHTS_DIR="${ROOT_DIR}/weights/sam2"

mkdir -p "${VENDOR_DIR}" "${WEIGHTS_DIR}"

GIT="git"
WGET="wget"
if command -v proxy >/dev/null 2>&1; then
  echo "[Info] Using proxy wrapper for git/wget downloads."
  GIT="proxy git"
  WGET="proxy wget"
fi

SAM2_REPO_URL="${SAM2_REPO_URL:-https://github.com/facebookresearch/sam2}"
SAM2_COMMIT="${SAM2_COMMIT:-}"

if [[ -d "${SAM2_DIR}/.git" ]]; then
  echo "[Info] SAM2 repo already exists: ${SAM2_DIR} (skip clone)"
else
  echo "[Info] Cloning SAM2: ${SAM2_REPO_URL} -> ${SAM2_DIR}"
  ${GIT} clone "${SAM2_REPO_URL}" "${SAM2_DIR}"
fi

if [[ -n "${SAM2_COMMIT}" ]]; then
  echo "[Info] Checking out SAM2 commit: ${SAM2_COMMIT}"
  (cd "${SAM2_DIR}" && ${GIT} fetch --all --tags && ${GIT} checkout "${SAM2_COMMIT}")
fi

if [[ -n "${SAM2_CKPT_URL:-}" ]]; then
  out_name="${SAM2_CKPT_NAME:-$(basename "${SAM2_CKPT_URL}")}"
  out_path="${WEIGHTS_DIR}/${out_name}"
  if [[ -f "${out_path}" ]]; then
    echo "[Info] Checkpoint exists: ${out_path}"
  else
    echo "[Info] Downloading checkpoint -> ${out_path}"
    ${WGET} -O "${out_path}" "${SAM2_CKPT_URL}"
  fi
else
  echo "[Info] No checkpoint downloaded (SAM2_CKPT_URL not set)."
  echo "[Hint] Put SAM2 checkpoints under: ${WEIGHTS_DIR}"
fi

echo "[Done] SAM2 vendor checkout ready at: ${SAM2_DIR}"
echo "[Next] Create conda env + install deps:"
echo "  bash ${EXT_DIR}/setup_env.sh"

