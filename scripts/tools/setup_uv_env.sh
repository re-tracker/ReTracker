#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/tools/setup_uv_env.sh [options]

Options:
  --python <version_or_path>  Python for uv venv (default: 3.10)
  --venv <path>               Virtual env dir (default: .venv)
  --extras <csv>              Optional extras, e.g. train,eval,apps,dev
  --no-deps                   Install project editable without dependencies
  -h, --help                  Show this help

Examples:
  bash scripts/tools/setup_uv_env.sh
  bash scripts/tools/setup_uv_env.sh --extras train
  bash scripts/tools/setup_uv_env.sh --extras train,dev
  bash scripts/tools/setup_uv_env.sh --extras eval --venv .venv-eval
  bash scripts/tools/setup_uv_env.sh --no-deps
EOF
}

PYTHON_SPEC="3.10"
VENV_DIR=".venv"
EXTRAS=""
NO_DEPS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON_SPEC="$2"
      shift 2
      ;;
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    --extras)
      EXTRAS="$2"
      shift 2
      ;;
    --no-deps)
      NO_DEPS=1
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

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup_uv_env] uv not found; installing via pip..."
  python -m pip install --user -U uv
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

echo "[setup_uv_env] Creating venv at $VENV_DIR (python=$PYTHON_SPEC)"
uv venv "$VENV_DIR" --python "$PYTHON_SPEC"

INSTALL_CMD=(uv pip install --python "$VENV_DIR/bin/python" -e)
if [[ -n "$EXTRAS" ]]; then
  INSTALL_CMD+=(".[$EXTRAS]")
else
  INSTALL_CMD+=(".")
fi
if [[ "$NO_DEPS" == "1" ]]; then
  INSTALL_CMD+=(--no-deps)
fi

echo "[setup_uv_env] Installing with: ${INSTALL_CMD[*]}"
"${INSTALL_CMD[@]}"

cat <<EOF
[setup_uv_env] Done.
Activate env:
  source $VENV_DIR/bin/activate

Sanity checks:
  $VENV_DIR/bin/python -c "import retracker; print(retracker.__version__)"
  $VENV_DIR/bin/retracker --help
EOF
