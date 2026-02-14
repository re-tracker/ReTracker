#!/usr/bin/env bash
# Convenience launcher for MegaDepth multi-view (anchor + K targets) training.
#
# This is a thin wrapper around `scripts/train/train.sh` that selects the
# correct exp_config:
# - Full:  configs/train/matching_megadepth_multiview.yaml
# - Debug: configs/train/debug/matching_megadepth_multiview.yaml
#
# Usage:
#   conda activate retracker_env
#   bash experiments/training/train_megadepth_multiview.sh <run_name> [--debug] [extra args...]
#
# Examples:
#   # Full training config (bf16 by default in stage4_unified.yaml)
#   bash experiments/training/train_megadepth_multiview.sh megadepth_mv \
#     --trainer.accelerator=gpu --trainer.devices=1
#
#   # Local smoke / small run
#   bash experiments/training/train_megadepth_multiview.sh megadepth_mv_debug --debug \
#     --trainer.accelerator=gpu --trainer.devices=1
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash experiments/training/train_megadepth_multiview.sh <run_name> [--debug] [--config PATH] [extra args...]

Options:
  --debug         Use the debug exp_config (max_steps=10, debug scene list)
  --make_dummy_data  Create a tiny repo-local MegaDepth-like dataset under `data/` (gitignored)
  --config PATH   Override the exp_config path entirely

Notes:
  - This script does NOT activate conda for you. Run:
      conda activate retracker_env
  - Extra args are forwarded to `scripts/train/train.sh` / LightningCLI.
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

RUN_NAME="$1"
shift

CONFIG="configs/train/matching_megadepth_multiview.yaml"
MAKE_DUMMY_DATA=0

if [[ "${1:-}" == "--debug" ]]; then
  CONFIG="configs/train/debug/matching_megadepth_multiview.yaml"
  shift
fi

if [[ "${1:-}" == "--make_dummy_data" ]]; then
  MAKE_DUMMY_DATA=1
  shift
fi

if [[ "${1:-}" == "--config" ]]; then
  if [[ $# -lt 2 ]]; then
    echo "Error: --config requires a path" >&2
    exit 1
  fi
  CONFIG="$2"
  shift 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ "$MAKE_DUMMY_DATA" == "1" ]]; then
  echo "[megadepth_multiview] Creating dummy MegaDepth-like data under ./data (gitignored)"
  python experiments/training/make_dummy_megadepth_multiview_data.py
fi

echo "[megadepth_multiview] repo_root:  $REPO_ROOT"
echo "[megadepth_multiview] run_name:   $RUN_NAME"
echo "[megadepth_multiview] exp_config: $CONFIG"
echo "[megadepth_multiview] extra args: ${*:-<none>}"

bash scripts/train/train.sh stage4 "$RUN_NAME" --exp_config "$CONFIG" "$@"
