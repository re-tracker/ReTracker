#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/tools/docker_run.sh [options] [-- <retracker args...>]

Options:
  --tag <image:tag>           Docker image tag (default: retracker:latest)
  --gpus <value>              docker --gpus value (e.g. all)
  --workspace <path>          Host workspace to mount (default: current dir)
  --data <path>               Host data dir to mount (optional)
  --weights <path>            Host weights dir to mount (optional)
  --outputs <path>            Host outputs dir to mount (optional)
  --name <container_name>     Optional container name
  -h, --help                  Show help

Examples:
  # CLI help inside container
  bash scripts/tools/docker_run.sh -- --help

  # Run tracking app with mounted assets
  bash scripts/tools/docker_run.sh --gpus all \
    --data "$(pwd)/data" \
    --weights "$(pwd)/weights" \
    --outputs "$(pwd)/outputs" \
    -- apps tracking --help
EOF
}

IMAGE_TAG="retracker:latest"
GPUS=""
WORKSPACE_HOST="$(pwd)"
DATA_HOST=""
WEIGHTS_HOST=""
OUTPUTS_HOST=""
CONTAINER_NAME=""

ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)
      IMAGE_TAG="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --workspace)
      WORKSPACE_HOST="$2"
      shift 2
      ;;
    --data)
      DATA_HOST="$2"
      shift 2
      ;;
    --weights)
      WEIGHTS_HOST="$2"
      shift 2
      ;;
    --outputs)
      OUTPUTS_HOST="$2"
      shift 2
      ;;
    --name)
      CONTAINER_NAME="$2"
      shift 2
      ;;
    --)
      shift
      ARGS=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      ARGS=("$@")
      break
      ;;
  esac
done

if ! command -v docker >/dev/null 2>&1; then
  echo "[docker_run] docker not found in PATH" >&2
  exit 1
fi

RUN_CMD=(
  docker run --rm -it
  --shm-size=8g
  -v "${WORKSPACE_HOST}:/workspace/retracker"
  -w /workspace/retracker
)

if [[ -n "$GPUS" ]]; then
  RUN_CMD+=(--gpus "$GPUS")
fi
if [[ -n "$CONTAINER_NAME" ]]; then
  RUN_CMD+=(--name "$CONTAINER_NAME")
fi
if [[ -n "$DATA_HOST" ]]; then
  RUN_CMD+=( -v "${DATA_HOST}:/workspace/retracker/data" )
fi
if [[ -n "$WEIGHTS_HOST" ]]; then
  RUN_CMD+=( -v "${WEIGHTS_HOST}:/workspace/retracker/weights" )
fi
if [[ -n "$OUTPUTS_HOST" ]]; then
  RUN_CMD+=( -v "${OUTPUTS_HOST}:/workspace/retracker/outputs" )
fi

RUN_CMD+=( "$IMAGE_TAG" )

if [[ ${#ARGS[@]} -gt 0 ]]; then
  RUN_CMD+=("${ARGS[@]}")
else
  RUN_CMD+=("--help")
fi

echo "[docker_run] Running: ${RUN_CMD[*]}"
"${RUN_CMD[@]}"

