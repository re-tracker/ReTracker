# Model Zoo

This repository does not store large binary checkpoints in git. Place downloaded
weights under `weights/` (gitignored) or set an absolute path in
`configs/paths_local.yaml`.

## ReTracker Checkpoints

Canonical aliases are managed in `retracker/configs/checkpoints_latest.yaml`.

- `latest` / `latest-standard` -> current standard checkpoint
- `latest-light` -> current light checkpoint

| Name | Description | Download |
|------|-------------|----------|
| `retracker_b1.7_wo_dinov3.ckpt` | Full model (DINOv3/ConvNeXt stripped for open-source release) | [Google Drive](https://drive.google.com/file/d/1lkjD8CdnDxwGlDQVazcQubfVIRNgNlPr/view?usp=drive_link) |
| `retracker_light_b1.7_wo_dinov3.ckpt` | Lightweight model (DINOv3/ConvNeXt stripped) | [Google Drive](https://drive.google.com/file/d/1tlffIRQCHYTLCYbSIFqatESLmixLjlR9/view?usp=drive_link) |

### Download Instructions

```bash
# Automated download (recommended)
bash scripts/tools/download_checkpoints.sh

# Or download a single model only:
# bash scripts/tools/download_checkpoints.sh --model full
# bash scripts/tools/download_checkpoints.sh --model light

# Manual download with gdown (optional)
pip install gdown

mkdir -p weights

# Full wo_dinov3 model
gdown 1lkjD8CdnDxwGlDQVazcQubfVIRNgNlPr -O weights/retracker_b1.7_wo_dinov3.ckpt

# Light wo_dinov3 model
gdown 1tlffIRQCHYTLCYbSIFqatESLmixLjlR9 -O weights/retracker_light_b1.7_wo_dinov3.ckpt
```

### Notes

- If you change the file location, update `PRETRAINED_CKPT` in
  `configs/paths_local.yaml`.
- For stable integration, prefer aliases (`latest`, `latest-standard`,
  `latest-light`) in scripts and automation.
- Apps and evaluation scripts accept explicit checkpoint paths via CLI
  flags (e.g., `--ckpt_path`).
- ReTracker supports split-checkpoint loading: when a companion
  `*_dinov3_only.ckpt` exists, it is auto-merged with `*_wo_dinov3.ckpt`.
- Training can export space-saving split checkpoints under
  `version_shared_ckpt/last_wo_dinov3.ckpt` and `version_shared_ckpt/dinov3_only.ckpt`.

## Backbone Weights (DINOv3)

DINOv3 weights are not bundled. You can either:

- **Auto-download**: set `DINOV3_WEIGHTS: null` and `DINOV3_REPO: "auto"` in
  `configs/paths_local.yaml`, or
- **Offline mode**: download the weights separately and point `DINOV3_WEIGHTS`
  to the local file, optionally setting `DINOV3_REPO` to a local clone of the
  DINOv3 repo for torch.hub.

## Third-Party Benchmark Weights

The multi-method benchmark under `experiments/benchmark/` has a helper script:

```bash
bash experiments/benchmark/scripts/install_third_party.sh
```

It downloads Track-On2, CoTracker3, and TAPIR checkpoints into
`experiments/benchmark/checkpoints/` and clones the required third-party repos.
