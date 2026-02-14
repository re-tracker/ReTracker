#!/usr/bin/env bash
set -euo pipefail

# Thin wrapper for a recurring experiment profile:
# - debug run selection (run_name contains "debug")
# - tracking dataset forced to panning_movie
# - DDP/multi-node knobs via env vars

RUN_NAME="${1:-panning_debug_exp}"
shift || true

export RETRACKER_TRAINER_ACCELERATOR="${RETRACKER_TRAINER_ACCELERATOR:-gpu}"
export RETRACKER_TRAINER_STRATEGY="${RETRACKER_TRAINER_STRATEGY:-ddp}"
export RETRACKER_TRAINER_NUM_NODES="${RETRACKER_TRAINER_NUM_NODES:-1}"
export RETRACKER_TRAINER_DEVICES="${RETRACKER_TRAINER_DEVICES:-8}"
export RETRACKER_TRAINER_PRECISION="${RETRACKER_TRAINER_PRECISION:-bf16-mixed}"
export RETRACKER_BATCH_SIZE="${RETRACKER_BATCH_SIZE:-1}"
export RETRACKER_TRACKING_DATASET_NAMES_JSON='["panning_movie"]'

if [[ "${RUN_NAME,,}" != *"debug"* ]]; then
  RUN_NAME="${RUN_NAME}_debug"
fi

bash scripts/train/train.sh stage4 "${RUN_NAME}" "$@"

