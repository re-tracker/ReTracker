#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Download DAVIS 2016 video segmentation dataset.

Usage:
  bash scripts/tools/download_davis2016.sh [dataset_root]

Defaults:
  dataset_root = ./data/davis2016

Environment variables:
  DAVIS2016_URL  Override download URL (default points to ETHZ DAVIS host).

Expected layout after unzip:
  <dataset_root>/DAVIS/
    JPEGImages/480p/<seq>/*.jpg
    Annotations/480p/<seq>/*.png
    ImageSets/2016/val.txt  (official DAVIS2016 layout)
    ImageSets/480p/val.txt  (legacy davis.zip layout)
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${1:-${REPO_ROOT}/data/davis2016}"
ROOT="$(readlink -f "${ROOT}")"

# DAVIS site occasionally changes hosts/paths; keep a stable default but allow override.
URL="${DAVIS2016_URL:-https://graphics.ethz.ch/Downloads/Data/Davis/davis.zip}"
ZIP_PATH="${ROOT}/DAVIS-2016.zip"

WGET="wget"
if command -v proxy >/dev/null 2>&1; then
  WGET="proxy wget"
fi

mkdir -p "${ROOT}"

if [[ -f "${ROOT}/DAVIS/ImageSets/2016/val.txt" || -f "${ROOT}/DAVIS/ImageSets/480p/val.txt" ]]; then
  echo "[Info] DAVIS2016 already extracted: ${ROOT}/DAVIS"
  exit 0
fi

if [[ -f "${ZIP_PATH}" && -s "${ZIP_PATH}" ]]; then
  echo "[Info] Zip exists: ${ZIP_PATH}"
else
  echo "[Info] Downloading DAVIS2016 -> ${ZIP_PATH}"
  ${WGET} --progress=dot:giga -O "${ZIP_PATH}" "${URL}"
fi

echo "[Info] Unzipping..."
unzip -o "${ZIP_PATH}" -d "${ROOT}" >/dev/null

echo "[Done] DAVIS2016 ready at: ${ROOT}"
echo "[Check] One of the following should exist:"
echo "  ${ROOT}/DAVIS/ImageSets/2016/val.txt"
echo "  ${ROOT}/DAVIS/ImageSets/480p/val.txt"
