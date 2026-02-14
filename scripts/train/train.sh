#!/usr/bin/env bash
# Training launcher (open-source friendly).
#
# This script intentionally avoids:
# - hard-coded personal paths
# - auto symlinking repo folders to private storage
# - cluster-specific helpers (daemons, environment activation)
#
# It is a thin wrapper around `python -m retracker.training.cli_pretty`.
#
# Requirements:
#   python -m pip install -e ".[train]"
#
# Usage:
#   bash scripts/train/train.sh stage4 <run_name> [--output_root DIR] [extra LightningCLI args...]
#
# Examples:
#   # Basic run
#   bash scripts/train/train.sh stage4 my_run
#
#   # Fast sanity check (1 train + 1 val batch)
#   bash scripts/train/train.sh stage4 smoke --trainer.fast_dev_run=1 --trainer.devices=1
#
#   # Choose a custom output root (default: ./outputs/training)
#   bash scripts/train/train.sh stage4 my_run --output_root ./outputs/training
#
# Notes:
# - Dataset/weights paths are configured via `configs/paths_local.yaml` (gitignored).
# - This script auto-resumes if `version_shared_ckpt/last.ckpt` exists (can be disabled via
#   `--no_resume`).
set -euo pipefail


usage() {
  cat <<'EOF'
Usage:
  bash scripts/train/train.sh stage4 <run_name> [--output_root DIR] [--no_git_sha] [--no_resume] [extra args...]

Stage:
  stage4  Uses configs/train/stage4_unified.yaml as base,
          merges configs/train/stage4_standard.yaml for normal runs,
          and merges configs/train/debug/stage4_debug.yaml for debug runs

Environment variables:
  RETRACKER_OUTPUT_ROOT      Override the output root directory (default: ./outputs/training)
  RETRACKER_APPEND_GIT_SHA   1/0, append _<gitsha> to run_name (default: 1)
  RETRACKER_AUTO_RESUME      1/0, auto-resume when last.ckpt exists (default: 1)
  RETRACKER_TB_VERSION       TensorBoard subdir name (default: tb)
  RETRACKER_TRAINER_ACCELERATOR          Optional default for --trainer.accelerator (e.g. gpu)
  RETRACKER_TRAINER_STRATEGY             Optional default for --trainer.strategy (e.g. ddp)
  RETRACKER_TRAINER_NUM_NODES            Optional default for --trainer.num_nodes
  RETRACKER_TRAINER_DEVICES              Optional default for --trainer.devices
  RETRACKER_TRAINER_PRECISION            Optional default for --trainer.precision
  RETRACKER_BATCH_SIZE                   Optional default for unified batch size
  RETRACKER_TRACKING_DATASET_NAMES_JSON  Optional default for tracking dataset_name JSON
  RETRACKER_TRACKING_SEQUENCE_LENGTH     Optional default for tracking s/s_frames (all datasets)
  RETRACKER_SEQUENCE_MODE                Optional default for model sequence_mode (online/offline/sliding_window)
  RETRACKER_JOINT_VIDEO_FRAMES           Optional default for model joint_video_forward_frames
  RETRACKER_JOINT_VIDEO_SLIDING          Optional default for model joint_video_forward_sliding (true/false)
  RETRACKER_JOINT_VIDEO_OVERLAP          Optional default for model joint_video_forward_overlap
  RETRACKER_PRETRAINED_CKPT              Optional default for model pretrained checkpoint path

Examples:
  bash scripts/train/train.sh stage4 my_exp
  bash scripts/train/train.sh stage4 my_exp --trainer.devices=1 --trainer.precision=bf16-mixed
  bash scripts/train/train.sh stage4 debug_run --trainer.fast_dev_run=1
EOF
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

STAGE="$1"
RUN_NAME="$2"
shift 2

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUTPUT_ROOT="${RETRACKER_OUTPUT_ROOT:-./outputs/training}"
APPEND_GIT_SHA="${RETRACKER_APPEND_GIT_SHA:-1}"
AUTO_RESUME="${RETRACKER_AUTO_RESUME:-1}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --output_root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --no_git_sha)
      APPEND_GIT_SHA=0
      shift
      ;;
    --no_resume)
      AUTO_RESUME=0
      shift
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$STAGE" != "stage4" ]]; then
  echo "Error: unsupported stage: $STAGE" >&2
  echo "Only 'stage4' is supported by this script." >&2
  exit 1
fi

DEFAULTS_CONFIG="configs/train/stage4_unified.yaml"
STANDARD_EXP_CONFIG="configs/train/stage4_standard.yaml"
DEBUG_EXP_CONFIG="configs/train/debug/stage4_debug.yaml"
TRAINER_CONFIG="configs/train/trainer_default.yaml"

if [[ ! -f "$DEFAULTS_CONFIG" ]]; then
  echo "Error: missing config: $DEFAULTS_CONFIG" >&2
  exit 1
fi
if [[ ! -f "$TRAINER_CONFIG" ]]; then
  echo "Error: missing config: $TRAINER_CONFIG" >&2
  exit 1
fi

GIT_SHA="nogit"
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  GIT_SHA="$(git rev-parse --short HEAD)"
fi

RUN_ID="$RUN_NAME"
if [[ "$APPEND_GIT_SHA" == "1" ]]; then
  RUN_ID="${RUN_NAME}_${GIT_SHA}"
fi

RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
SHARED_CKPT_DIR="${RUN_DIR}/version_shared_ckpt"
RESUME_CKPT="${SHARED_CKPT_DIR}/last.ckpt"
TB_VERSION="${RETRACKER_TB_VERSION:-tb}"

mkdir -p "$OUTPUT_ROOT"
mkdir -p "$RUN_DIR/meta"

# Convenience alias for checkpoints (keeps backwards compatibility with existing scripts).
ln -sfn "version_shared_ckpt" "${RUN_DIR}/ckpt" 2>/dev/null || true

# Decide whether we should use the debug exp_config automatically.
EXP_CONFIG_ARG=()
RUN_NAME_LOWER="${RUN_NAME,,}"
if [[ "$RUN_NAME_LOWER" == *"debug"* ]]; then
  if [[ -f "$DEBUG_EXP_CONFIG" ]]; then
    EXP_CONFIG_ARG=(--exp_config "$DEBUG_EXP_CONFIG")
  else
    echo "Warning: debug config not found: $DEBUG_EXP_CONFIG (continuing without it)" >&2
  fi
else
  if [[ -f "$STANDARD_EXP_CONFIG" ]]; then
    EXP_CONFIG_ARG=(--exp_config "$STANDARD_EXP_CONFIG")
  else
    echo "Warning: standard exp config not found: $STANDARD_EXP_CONFIG (continuing without it)" >&2
  fi
fi

CKPT_ARG=()
RESUME_NOTE="fresh"
if [[ "$AUTO_RESUME" == "1" && -f "$RESUME_CKPT" ]]; then
  RESUME_NOTE="resume"
  CKPT_ARG=(--ckpt_path="$RESUME_CKPT")

  # If the run was created before we pinned TB logs to `tb/`, keep continuity by
  # aliasing `tb -> version_N` (latest) on first resume.
  if [[ "$TB_VERSION" == "tb" && ! -e "${RUN_DIR}/tb" ]]; then
    latest_tb_dir=""
    latest_tb_num=-1
    while IFS= read -r -d '' d; do
      base="$(basename "$d")"
      if [[ "$base" =~ ^version_([0-9]+)$ ]]; then
        n="${BASH_REMATCH[1]}"
        if (( n > latest_tb_num )); then
          latest_tb_num="$n"
          latest_tb_dir="$d"
        fi
      fi
    done < <(find "$RUN_DIR" -maxdepth 1 -type d -name 'version_*' -print0 2>/dev/null || true)

    if [[ -n "$latest_tb_dir" ]]; then
      if ln -s "$(basename "$latest_tb_dir")" "${RUN_DIR}/tb" 2>/dev/null; then
        echo "[train] TensorBoard alias: ${RUN_DIR}/tb -> ${latest_tb_dir}"
      else
        echo "[train] Warning: failed to create TensorBoard alias at ${RUN_DIR}/tb" >&2
      fi
    fi
  fi
else
  RESUME_NOTE="fresh"
fi

# Optional environment-driven defaults for recurring experiment knobs.
# Explicit CLI args still win because they are appended later in the command.
DEFAULT_EXTRA_ARGS=()
if [[ -n "${RETRACKER_TRAINER_ACCELERATOR:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--trainer.accelerator="${RETRACKER_TRAINER_ACCELERATOR}")
fi
if [[ -n "${RETRACKER_TRAINER_STRATEGY:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--trainer.strategy="${RETRACKER_TRAINER_STRATEGY}")
fi
if [[ -n "${RETRACKER_TRAINER_NUM_NODES:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--trainer.num_nodes="${RETRACKER_TRAINER_NUM_NODES}")
fi
if [[ -n "${RETRACKER_TRAINER_DEVICES:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--trainer.devices="${RETRACKER_TRAINER_DEVICES}")
fi
if [[ -n "${RETRACKER_TRAINER_PRECISION:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--trainer.precision="${RETRACKER_TRAINER_PRECISION}")
fi
if [[ -n "${RETRACKER_BATCH_SIZE:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--data.init_args.unified_config.batch_size="${RETRACKER_BATCH_SIZE}")
fi
if [[ -n "${RETRACKER_TRACKING_DATASET_NAMES_JSON:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.dataset_name="${RETRACKER_TRACKING_DATASET_NAMES_JSON}")
fi
if [[ -n "${RETRACKER_TRACKING_SEQUENCE_LENGTH:-}" ]]; then
  TRACK_SEQ_LEN="${RETRACKER_TRACKING_SEQUENCE_LENGTH}"
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_frames="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_k="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_frames_k="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_m="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_frames_m="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_p="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_frames_p="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.S_c3k="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.S_frames_c3k="${TRACK_SEQ_LEN}")
  DEFAULT_EXTRA_ARGS+=(--data.init_args.video_config.dataset.s_e="${TRACK_SEQ_LEN}")
fi
if [[ -n "${RETRACKER_SEQUENCE_MODE:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--model.config.retracker_config.sequence_mode="${RETRACKER_SEQUENCE_MODE}")
fi
if [[ -n "${RETRACKER_JOINT_VIDEO_FRAMES:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--model.config.retracker_config.joint_video_forward_frames="${RETRACKER_JOINT_VIDEO_FRAMES}")
fi
if [[ -n "${RETRACKER_JOINT_VIDEO_SLIDING:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--model.config.retracker_config.joint_video_forward_sliding="${RETRACKER_JOINT_VIDEO_SLIDING}")
fi
if [[ -n "${RETRACKER_JOINT_VIDEO_OVERLAP:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--model.config.retracker_config.joint_video_forward_overlap="${RETRACKER_JOINT_VIDEO_OVERLAP}")
fi
if [[ -n "${RETRACKER_PRETRAINED_CKPT:-}" ]]; then
  DEFAULT_EXTRA_ARGS+=(--model.pretrained_ckpt="${RETRACKER_PRETRAINED_CKPT}")
fi

echo "================================================================================"
echo "[train] ReTracker launch"
printf "  %-14s %s\n" "stage:" "$STAGE"
printf "  %-14s %s\n" "run_id:" "$RUN_ID"
printf "  %-14s %s\n" "run_dir:" "$RUN_DIR"
printf "  %-14s %s\n" "tb_dir:" "${RUN_DIR}/${TB_VERSION}"
printf "  %-14s %s\n" "resume:" "$RESUME_NOTE"
if [[ "$RESUME_NOTE" == "resume" ]]; then
  printf "  %-14s %s\n" "ckpt_path:" "$RESUME_CKPT"
fi
printf "  %-14s %s\n" "defaults:" "$DEFAULTS_CONFIG"
if [[ ${#EXP_CONFIG_ARG[@]} -gt 0 ]]; then
  printf "  %-14s %s\n" "exp_config:" "${EXP_CONFIG_ARG[1]}"
fi
printf "  %-14s %s\n" "output_root:" "$OUTPUT_ROOT"
printf "  %-14s %s\n" "defaults_args:" "${DEFAULT_EXTRA_ARGS[*]:-<none>}"
printf "  %-14s %s\n" "extra_args:" "${EXTRA_ARGS[*]:-<none>}"
echo "================================================================================"

# Persist minimal run metadata for reproducibility / debugging.
{
  echo "stage=$STAGE"
  echo "run_name=$RUN_NAME"
  echo "run_id=$RUN_ID"
  echo "git_sha=$GIT_SHA"
  echo "defaults_config=$DEFAULTS_CONFIG"
  if [[ ${#EXP_CONFIG_ARG[@]} -gt 0 ]]; then
    echo "exp_config=${EXP_CONFIG_ARG[1]}"
  fi
  echo "trainer_config=$TRAINER_CONFIG"
  echo "output_root=$OUTPUT_ROOT"
  echo "run_dir=$RUN_DIR"
  echo "tb_version=$TB_VERSION"
  if [[ -n "${RETRACKER_TRAINER_ACCELERATOR:-}" ]]; then
    echo "default_trainer_accelerator=${RETRACKER_TRAINER_ACCELERATOR}"
  fi
  if [[ -n "${RETRACKER_TRAINER_STRATEGY:-}" ]]; then
    echo "default_trainer_strategy=${RETRACKER_TRAINER_STRATEGY}"
  fi
  if [[ -n "${RETRACKER_TRAINER_NUM_NODES:-}" ]]; then
    echo "default_trainer_num_nodes=${RETRACKER_TRAINER_NUM_NODES}"
  fi
  if [[ -n "${RETRACKER_TRAINER_DEVICES:-}" ]]; then
    echo "default_trainer_devices=${RETRACKER_TRAINER_DEVICES}"
  fi
  if [[ -n "${RETRACKER_TRAINER_PRECISION:-}" ]]; then
    echo "default_trainer_precision=${RETRACKER_TRAINER_PRECISION}"
  fi
  if [[ -n "${RETRACKER_BATCH_SIZE:-}" ]]; then
    echo "default_batch_size=${RETRACKER_BATCH_SIZE}"
  fi
  if [[ -n "${RETRACKER_TRACKING_DATASET_NAMES_JSON:-}" ]]; then
    echo "default_tracking_dataset_names_json=${RETRACKER_TRACKING_DATASET_NAMES_JSON}"
  fi
  if [[ -n "${RETRACKER_TRACKING_SEQUENCE_LENGTH:-}" ]]; then
    echo "default_tracking_sequence_length=${RETRACKER_TRACKING_SEQUENCE_LENGTH}"
  fi
  if [[ -n "${RETRACKER_SEQUENCE_MODE:-}" ]]; then
    echo "default_sequence_mode=${RETRACKER_SEQUENCE_MODE}"
  fi
  if [[ -n "${RETRACKER_JOINT_VIDEO_FRAMES:-}" ]]; then
    echo "default_joint_video_frames=${RETRACKER_JOINT_VIDEO_FRAMES}"
  fi
  if [[ -n "${RETRACKER_JOINT_VIDEO_SLIDING:-}" ]]; then
    echo "default_joint_video_sliding=${RETRACKER_JOINT_VIDEO_SLIDING}"
  fi
  if [[ -n "${RETRACKER_JOINT_VIDEO_OVERLAP:-}" ]]; then
    echo "default_joint_video_overlap=${RETRACKER_JOINT_VIDEO_OVERLAP}"
  fi
  if [[ -n "${RETRACKER_PRETRAINED_CKPT:-}" ]]; then
    echo "default_pretrained_ckpt=${RETRACKER_PRETRAINED_CKPT}"
  fi
  if [[ -f "$RESUME_CKPT" ]]; then
    echo "resume_ckpt=$RESUME_CKPT"
  fi
  echo "timestamp=$(date +%Y%m%d_%H%M%S)"
} > "${RUN_DIR}/meta/run.env"

# Snapshot the config files used at launch for future reproducibility, even if
# repo configs change later.
mkdir -p "${RUN_DIR}/meta/configs"
cp -f "$DEFAULTS_CONFIG" "${RUN_DIR}/meta/configs/$(basename "$DEFAULTS_CONFIG")"
cp -f "$TRAINER_CONFIG" "${RUN_DIR}/meta/configs/$(basename "$TRAINER_CONFIG")"
if [[ ${#EXP_CONFIG_ARG[@]} -gt 0 ]]; then
  cp -f "${EXP_CONFIG_ARG[1]}" "${RUN_DIR}/meta/configs/$(basename "${EXP_CONFIG_ARG[1]}")"
fi

# Run training.
#
# Note: we pass logger.save_dir with '=' (not as a separate token) because
# retracker.training.cli_pretty uses it to locate a shared temp-config directory when
# WORLD_SIZE > 1.
cmd=(
  python -m retracker.training.cli_pretty fit
  --trainer "$TRAINER_CONFIG"
  --defaults_config "$DEFAULTS_CONFIG"
  --trainer.logger.init_args.save_dir="$OUTPUT_ROOT"
  --trainer.logger.init_args.name="$RUN_ID"
  --trainer.logger.init_args.version="$TB_VERSION"
  --trainer.default_root_dir="$RUN_DIR"
  --model.dump_dir="$SHARED_CKPT_DIR"
)

# Keep compatibility with older Bash versions where `set -u` + empty-array
# expansion (e.g. "${arr[@]}") can raise "unbound variable".
if [[ ${#EXP_CONFIG_ARG[@]} -gt 0 ]]; then
  cmd+=("${EXP_CONFIG_ARG[@]}")
fi
if [[ ${#CKPT_ARG[@]} -gt 0 ]]; then
  cmd+=("${CKPT_ARG[@]}")
fi
if [[ ${#DEFAULT_EXTRA_ARGS[@]} -gt 0 ]]; then
  cmd+=("${DEFAULT_EXTRA_ARGS[@]}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  cmd+=("${EXTRA_ARGS[@]}")
fi

printf '%q ' "${cmd[@]}" > "${RUN_DIR}/meta/command.txt"
printf '\n' >> "${RUN_DIR}/meta/command.txt"

"${cmd[@]}"
  
