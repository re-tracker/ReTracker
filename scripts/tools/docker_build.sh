#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/tools/docker_build.sh [options]

Options:
  --tag <image:tag>           Docker image tag (default: retracker:latest)
  --python <version>          Python version build arg (default: 3.10)
  --extras <csv>              INSTALL_EXTRAS build arg (default: apps,eval)
  --torch-index-url <url>     TORCH_INDEX_URL build arg (optional)
  --no-cache                  Pass --no-cache to docker build
  -h, --help                  Show help

Examples:
  bash scripts/tools/docker_build.sh
  bash scripts/tools/docker_build.sh --tag retracker:train --extras train,eval,apps
  bash scripts/tools/docker_build.sh \
    --tag retracker:cu121 \
    --extras train,apps \
    --torch-index-url https://download.pytorch.org/whl/cu121
EOF
}

IMAGE_TAG="retracker:latest"
PYTHON_VERSION="3.10"
INSTALL_EXTRAS="apps,eval"
TORCH_INDEX_URL=""
NO_CACHE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)
      IMAGE_TAG="$2"
      shift 2
      ;;
    --python)
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --extras)
      INSTALL_EXTRAS="$2"
      shift 2
      ;;
    --torch-index-url)
      TORCH_INDEX_URL="$2"
      shift 2
      ;;
    --no-cache)
      NO_CACHE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if ! command -v docker >/dev/null 2>&1; then
  echo "[docker_build] docker not found in PATH" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

BUILD_CMD=(
  docker build
  --build-arg "PYTHON_VERSION=${PYTHON_VERSION}"
  --build-arg "INSTALL_EXTRAS=${INSTALL_EXTRAS}"
)

if [[ -n "$TORCH_INDEX_URL" ]]; then
  BUILD_CMD+=(--build-arg "TORCH_INDEX_URL=${TORCH_INDEX_URL}")
fi

if [[ "$NO_CACHE" == "1" ]]; then
  BUILD_CMD+=(--no-cache)
fi

BUILD_CMD+=( -t "$IMAGE_TAG" . )

echo "[docker_build] Running: ${BUILD_CMD[*]}"
"${BUILD_CMD[@]}"

echo "[docker_build] Done: ${IMAGE_TAG}"

