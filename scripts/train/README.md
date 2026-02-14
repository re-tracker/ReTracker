# Training Scripts

This folder contains small, user-facing launchers for training ReTracker.

The project uses LightningCLI under `retracker/training/cli.py`. By default the
shell wrappers call `retracker/training/cli_pretty.py`, which preserves the
same behavior but prints a cleaner launch summary + recommended settings tips.
The wrappers here are intentionally thin and avoid machine-specific assumptions.

## Prerequisites

Install training dependencies:

```bash
python -m pip install -e ".[train]"
```

For fresh conda envs, you can also use the on-demand profile installer
(after installing PyTorch):

```bash
# install training profile only
bash scripts/tools/install_demo_deps.sh train

# or install common demos + training
bash scripts/tools/install_demo_deps.sh common train
```

Configure your dataset paths (recommended):

```bash
cp configs/paths_local.yaml.example configs/paths_local.yaml
$EDITOR configs/paths_local.yaml
```

## Stage4 (Unified) Training

The canonical entrypoint is:

```bash
bash scripts/train/train.sh stage4 <run_name> [extra LightningCLI args...]
```

Examples:

```bash
# Standard run (run_name  debug):
#   tracking: panning_movie
#   matching: MegaDepth + ScanNet (1:1)
bash scripts/train/train.sh stage4 my_exp

# Debug run (run_name  debug):
#   tracking: pointodyssey
#   matching: MegaDepth debug subset
bash scripts/train/train.sh stage4 debug_run --trainer.fast_dev_run=1 --trainer.devices=1

# Override output root (default: ./outputs/training)
bash scripts/train/train.sh stage4 my_exp --output_root ./outputs/training

# Disable auto-resume
bash scripts/train/train.sh stage4 my_exp --no_resume
```

Notes:
- The script auto-resumes from `outputs/training/<run_id>/version_shared_ckpt/last.ckpt`
  if it exists.
- Step checkpoints are capped to the latest 2 files (every 300 steps by default).
- TensorBoard logs are written to `outputs/training/<run_id>/tb/` (stable across resume).
  Override the subdir via `RETRACKER_TB_VERSION`.
- The exact launch command and basic metadata are saved under `outputs/training/<run_id>/meta/`.
- The launch-time config files are snapshotted under `outputs/training/<run_id>/meta/configs/`.
- `outputs/training/<run_id>/ckpt/` is a convenience symlink to `version_shared_ckpt/`.
- The script always uses `configs/train/stage4_unified.yaml` as the base config.
- If `<run_name>` contains `debug` (case-insensitive), it merges
  `configs/train/debug/stage4_debug.yaml`.
- If `<run_name>` does not contain `debug`, it merges
  `configs/train/stage4_standard.yaml`.
- You can set recurring default knobs via env vars (useful for multi-node/multi-GPU wrappers):
  - `RETRACKER_TRAINER_ACCELERATOR`, `RETRACKER_TRAINER_STRATEGY`, `RETRACKER_TRAINER_NUM_NODES`,
    `RETRACKER_TRAINER_DEVICES`, `RETRACKER_TRAINER_PRECISION`
  - `RETRACKER_BATCH_SIZE`
  - `RETRACKER_TRACKING_DATASET_NAMES_JSON` (e.g. `'["panning_movie"]'`)
  - `RETRACKER_TRACKING_SEQUENCE_LENGTH` (sets tracking `s/s_frames` for all tracking datasets)
  - `RETRACKER_SEQUENCE_MODE` (`online`/`offline`/`sliding_window`)
  - `RETRACKER_JOINT_VIDEO_FRAMES`, `RETRACKER_JOINT_VIDEO_SLIDING`, `RETRACKER_JOINT_VIDEO_OVERLAP`
  - `RETRACKER_PRETRAINED_CKPT`

### Experiment Wrapper: Panning Debug DDP

If you want a single shell to tweak for one recurring experiment profile, use:

```bash
bash scripts/train/train_stage4_panning_debug_ddp.sh panning_debug_exp
```

Defaults in this wrapper:
- auto-append `debug` to run name if missing
- force tracking dataset to `panning_movie`
- set DDP-friendly defaults via env vars (`num_nodes`, `devices`, `precision`, `batch_size`)

### Experiment Wrapper: Remote Offline24

For formal remote training where tracking clips are always 24 frames and forward uses offline
sliding-window overlap:

```bash
bash scripts/train/train_stage4_remote_offline24.sh my_formal_run
```

Defaults in this wrapper:
- tracking sequence length fixed to 24 (`s/s_frames` for tracking datasets)
- `sequence_mode=offline`
- `joint_video_forward_frames=24`
- `joint_video_forward_sliding=true`
- `joint_video_forward_overlap=0.5`
- DDP/multi-node defaults from env (`accelerator/strategy/num_nodes/devices/precision`)
- default pretrained checkpoint `retracker_b1.7_wo_dinov3.ckpt` if found at
  `weights/retracker_b1.7_wo_dinov3.ckpt`
  (falls back to a legacy checkpoint filename for backward compatibility)

## Smoke Test (No External Datasets)

If you just want to verify the training stack works (GPU, Lightning, imports),
use:

```bash
bash scripts/smoke/train_stage4_dummy.sh
```
