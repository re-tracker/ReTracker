#!/usr/bin/env bash
set -euo pipefail

# Wrapper for remote formal training with:
# - 24-frame tracking sequences
# - offline/sliding-window joint forward with overlap
# - DDP/multi-node compatible defaults (CLI args can still override)

RUN_NAME="${1:-stage4_offline24_exp}"
shift || true

if [[ -z "${RETRACKER_PRETRAINED_CKPT:-}" ]]; then
  if [[ -f "weights/retracker_b1.7_wo_dinov3.ckpt" ]]; then
    export RETRACKER_PRETRAINED_CKPT="weights/retracker_b1.7_wo_dinov3.ckpt"
  elif [[ -f "weights/retracker_b1.7.ckpt" ]]; then
    # Backward compatibility with legacy full checkpoint naming.
    export RETRACKER_PRETRAINED_CKPT="weights/retracker_b1.7.ckpt"
  fi
fi

export RETRACKER_TRAINER_ACCELERATOR="${RETRACKER_TRAINER_ACCELERATOR:-gpu}"
export RETRACKER_TRAINER_STRATEGY="${RETRACKER_TRAINER_STRATEGY:-ddp}"
export RETRACKER_TRAINER_NUM_NODES="${RETRACKER_TRAINER_NUM_NODES:-1}"
export RETRACKER_TRAINER_DEVICES="${RETRACKER_TRAINER_DEVICES:-8}"
export RETRACKER_TRAINER_PRECISION="${RETRACKER_TRAINER_PRECISION:-bf16-mixed}"

export RETRACKER_TRACKING_SEQUENCE_LENGTH="${RETRACKER_TRACKING_SEQUENCE_LENGTH:-24}"
export RETRACKER_SEQUENCE_MODE="${RETRACKER_SEQUENCE_MODE:-offline}"
export RETRACKER_JOINT_VIDEO_FRAMES="${RETRACKER_JOINT_VIDEO_FRAMES:-24}"
export RETRACKER_JOINT_VIDEO_SLIDING="${RETRACKER_JOINT_VIDEO_SLIDING:-true}"
export RETRACKER_JOINT_VIDEO_OVERLAP="${RETRACKER_JOINT_VIDEO_OVERLAP:-0.5}"

bash scripts/train/train.sh stage4 "${RUN_NAME}" "$@"
