#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Download DAVIS 2017 video object segmentation dataset (train/val, 480p).

Usage:
  bash scripts/tools/download_davis2017.sh [dataset_root]

Defaults:
  dataset_root = ./data/davis2017

Environment variables:
  DAVIS2017_URL  Override download URL (default points to ETHZ DAVIS host).

Expected layout after unzip:
  <dataset_root>/DAVIS/
    JPEGImages/480p/<seq>/*.jpg
    Annotations/480p/<seq>/*.png   (indexed masks, 0=bg, 1..K objects)
    ImageSets/2017/val.txt
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${1:-${REPO_ROOT}/data/davis2017}"
ROOT="$(readlink -f "${ROOT}")"

# DAVIS hosts occasionally change; keep a stable default but allow override.
URL="${DAVIS2017_URL:-https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip}"
ZIP_PATH="${ROOT}/DAVIS-2017-trainval-480p.zip"

WGET="wget"
if command -v proxy >/dev/null 2>&1; then
  WGET="proxy wget"
fi

mkdir -p "${ROOT}"

if [[ -f "${ROOT}/DAVIS/ImageSets/2017/val.txt" ]]; then
  echo "[Info] DAVIS2017 already extracted: ${ROOT}/DAVIS"
  exit 0
fi

if [[ -f "${ZIP_PATH}" && -s "${ZIP_PATH}" ]]; then
  echo "[Info] Zip exists: ${ZIP_PATH}"
else
  echo "[Info] Downloading DAVIS2017 -> ${ZIP_PATH}"
  ${WGET} --progress=dot:giga -O "${ZIP_PATH}" "${URL}"
fi

echo "[Info] Unzipping..."
unzip -o "${ZIP_PATH}" -d "${ROOT}" >/dev/null

echo "[Done] DAVIS2017 ready at: ${ROOT}"
echo "[Check] The following should exist:"
echo "  ${ROOT}/DAVIS/ImageSets/2017/val.txt"

