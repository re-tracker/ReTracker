# ReTracker

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation of **ReTracker: Exploring Image Matching for Robust Online Any Point Tracking** (ICCV 2025).

[[Paper]](https://openaccess.thecvf.com/content/ICCV2025/html/Tan_ReTracker_Exploring_Image_Matching_for_Robust_Online_Any_Point_Tracking_ICCV_2025_paper.html) | [[Project Page]](https://github.com/re-tracker/ReTracker)

## Roadmap

- Update the project page with more qualitative visualizations and videos,
  including VO and streaming results
  ([demo video](https://www.youtube.com/watch?v=QfXZq2ziwt0)).
- Expand app documentation with clearer usage guides, configs, and troubleshooting.
- Release ReTracker v2 checkpoints together with the next paper release.
- Provide interactive demos on Hugging Face and Google Colab.

## Installation

```bash
# Clone the repository
git clone https://github.com/re-tracker/ReTracker.git
cd ReTracker

# Create conda environment
conda env create -f environment.yaml
conda activate retracker_env
```

Install ReTracker:

```bash
pip install -e .
```

Quickstart:

```bash
# Download checkpoint
bash scripts/tools/download_checkpoints.sh --model full

# Smoke test demo (fast)
retracker apps tracking --demo \
  --max_frames 8 --grid_size 8 \
  --no-save_video --save_npz \
  --ckpt_path weights/retracker_b1.7_wo_dinov3.ckpt
```

Install directly from git repository:

```bash
# Core package
pip install "git+https://github.com/re-tracker/ReTracker.git"

# With evaluation extras (PEP 508 direct URL style)
pip install "retracker[eval] @ git+https://github.com/re-tracker/ReTracker.git"
```

### UV (optional)

If you prefer `uv` for environment and dependency management:

```bash
# One-shot setup helper (creates .venv and installs editable package)
bash scripts/tools/setup_uv_env.sh

# Optional: install extras
bash scripts/tools/setup_uv_env.sh --extras train
bash scripts/tools/setup_uv_env.sh --extras eval
bash scripts/tools/setup_uv_env.sh --extras apps
bash scripts/tools/setup_uv_env.sh --extras dev
bash scripts/tools/setup_uv_env.sh --extras train,dev

# Optional: for packaging-only sanity check (no dependencies)
bash scripts/tools/setup_uv_env.sh --no-deps --venv .venv-uv-min
```

Manual equivalent:

```bash
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e .
```

## Docker

This repo includes a Docker setup for CPU or GPU workflows.

Build image (default includes `apps,eval` extras):

```bash
docker build -t retracker:latest .
```

Or use the helper script:

```bash
bash scripts/tools/docker_build.sh
```

Build with custom extras:

```bash
docker build --build-arg INSTALL_EXTRAS=train,eval,apps -t retracker:train .
```

Helper script equivalent:

```bash
bash scripts/tools/docker_build.sh --tag retracker:train --extras train,eval,apps
```

Optional CUDA PyTorch wheel index at build time:

```bash
docker build \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
  --build-arg INSTALL_EXTRAS=train,apps \
  -t retracker:cu121 .
```

Run examples:

```bash
# Show CLI help
docker run --rm retracker:latest --help

# Mount local assets for evaluation/tracking
docker run --rm -it \
  -v "$(pwd)/data:/workspace/retracker/data" \
  -v "$(pwd)/weights:/workspace/retracker/weights" \
  retracker:latest apps tracking --help
```

Helper script equivalent:

```bash
# CPU
bash scripts/tools/docker_run.sh -- --help

# GPU + mounted assets
bash scripts/tools/docker_run.sh --gpus all \
  --data "$(pwd)/data" \
  --weights "$(pwd)/weights" \
  --outputs "$(pwd)/outputs" \
  -- apps tracking --help
```

For GPU runtime, use NVIDIA Container Toolkit (`docker run --gpus all ...`).

For evaluation:

```bash
pip install -e ".[eval]"
```

For training:

```bash
pip install -e ".[train]"
```

For runnable apps (tracking/streaming/multiview):

```bash
pip install -e ".[apps]"
```

On-demand demo profiles (recommended for fresh conda envs):

```bash
# (after installing PyTorch)
# Most demos (tracking/streaming/multiview)
bash scripts/tools/install_demo_deps.sh

# Add optional profiles as needed
bash scripts/tools/install_demo_deps.sh eval
bash scripts/tools/install_demo_deps.sh train
bash scripts/tools/install_demo_deps.sh vipe3d
```

Profile files live under `requirements/demos/`.

For development:

```bash
pip install -e ".[dev]"
```

## Pretrained Models

Download pretrained checkpoints from Google Drive:

| Model | Description | Download |
|-------|-------------|----------|
| `retracker_b1.7_wo_dinov3.ckpt` | Full model (DINOv3/ConvNeXt stripped for open-source release) | [Google Drive](https://drive.google.com/file/d/1lkjD8CdnDxwGlDQVazcQubfVIRNgNlPr/view?usp=drive_link) |
| `retracker_light_b1.7_wo_dinov3.ckpt` | Lightweight model (DINOv3/ConvNeXt stripped) | [Google Drive](https://drive.google.com/file/d/1tlffIRQCHYTLCYbSIFqatESLmixLjlR9/view?usp=drive_link) |

Canonical checkpoint aliases:

- `latest` / `latest-standard` (standard)
- `latest-light` (light)

Aliases are versioned in `retracker/configs/checkpoints_latest.yaml`.

```bash
# Automated download (recommended)
bash scripts/tools/download_checkpoints.sh

# This also refreshes local symlink aliases under weights/:
# - retracker_latest.ckpt
# - retracker_latest_standard.ckpt
# - retracker_latest_light.ckpt

# Or download one model only:
# bash scripts/tools/download_checkpoints.sh --model full
# bash scripts/tools/download_checkpoints.sh --model light
```

See `docs/MODEL_ZOO.md` for more details.

## Backbone Weights (DINOv3)

ReTracker uses a DINOv3 backbone. You have two common options:

- **Use split checkpoints (recommended for open-source)**:
  - main: `weights/*_wo_dinov3.ckpt` (public)
  - optional companion: `weights/*_dinov3_only.ckpt` (if available)
  - ReTracker auto-merges the companion when it exists.
- **Use only `*_wo_dinov3.ckpt` without companion**: keep DINOv3 enabled (do **not** use `--fast_start`) so
  the backbone is initialized from DINOv3 weights.
- **Use `--fast_start` only when DINOv3 weights are already available**
  (e.g. companion checkpoint present, or equivalent full checkpoint).

Access note:

In many clusters or enterprise environments, fetching DINOv3 from `torch.hub`
and/or downloading weights may require prior authorization (or may be blocked).

If your environment is already authorized for online access, you can use:

```yaml
# configs/paths_local.yaml
paths:
  DINOV3_REPO: "auto"
  DINOV3_WEIGHTS: null
```

Recommended for restricted environments (offline/manual):

1) Obtain the DINOv3 repo + pretrain weights through your authorized channel.
2) Put the DINOv3 pretrain weights at `weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`.
3) Set `DINOV3_REPO` to a local checkout of `facebookresearch/dinov3`
   (git clone or a pre-populated torch.hub cache checkout).

```yaml
# configs/paths_local.yaml
paths:
  DINOV3_REPO: "/abs/path/to/dinov3"
  DINOV3_WEIGHTS: "weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
```

## Quick Start

### Demo Video Tracking

```bash
# Download a checkpoint first (see above)
retracker apps tracking --demo --ckpt_path weights/retracker_b1.7_wo_dinov3.ckpt
```

### Track Your Own Video

```bash
retracker apps tracking --video_path path/to/video.mp4 --ckpt_path weights/retracker_b1.7_wo_dinov3.ckpt
```

### Streaming/Online Tracking

```bash
retracker apps streaming --source video_file --video_path path/to/video.mp4 --ckpt_path weights/retracker_b1.7_wo_dinov3.ckpt --record
```

Notes:
- `--ckpt_path` is required. Place checkpoints under `weights/` (gitignored).
- When using `*_wo_dinov3.ckpt` without a companion, ReTracker keeps the initialized DINOv3 backbone weights.
- `--fast_start` skips DINOv3 hub loading and is best used for smoke tests or when backbone weights are already prepared.

## CLI

After installation, the main entry point is:

```bash
retracker --help
```

Open-box verification (source checkout):

```bash
retracker apps --help
retracker train --help
retracker eval --help
```

From a source checkout, you can also run:

```bash
python -m retracker --help
```

## Data and Checkpoints

Copy the local path template and edit it for your machine:

```bash
cp configs/paths_local.yaml.example configs/paths_local.yaml
```

Large assets (datasets, weights, outputs, logs) are ignored by git. Keep them
under `data/`, `weights/`, and `outputs/`, or point `configs/paths_local.yaml`
to your existing locations.

For dataset setup and licensing notes, see `docs/DATASETS.md`.

## Evaluation

```bash
# Wrapper scripts (recommended)
bash scripts/evaluation/retracker_davis_first.sh latest [dataset_root]
bash scripts/evaluation/retracker_davis_first.sh latest-light [dataset_root]
bash scripts/evaluation/retracker_davis_first.sh <ckpt_path> [dataset_root]
```

See `scripts/evaluation/README.md` for environment variables and wrapper usage.

## Training

```bash
# Wrapper script (recommended)
bash scripts/train/train.sh stage4 <run_name> [extra_args...]

# Advanced: call the LightningCLI directly
# retracker train fit ...
```

See `scripts/train/README.md` for output layout and more examples.

Smoke test (no external datasets required):

```bash
bash scripts/smoke/train_stage4_dummy.sh
```

## Repository Structure

```
ReTracker/
├── retracker/          # Core library (models, training, evaluation, utils)
│   └── apps/           # Runnable applications (tracking/streaming/multiview)
├── configs/            # Training and evaluation configs
├── scripts/            # Launchers and utilities
├── docs/               # Documentation
└── third_party/        # External dependencies
```

## Citation

If you find this code useful, please cite our paper:

```bibtex
@InProceedings{Tan_2025_ICCV,
    author    = {Tan, Dongli and He, Xingyi and Peng, Sida and Gong, Yiqing and Zhu, Xing and Sun, Jiaming and Hu, Ruizhen and Shen, Yujun and Bao, Hujun and Zhou, Xiaowei},
    title     = {ReTracker: Exploring Image Matching for Robust Online Any Point Tracking},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {4306-4316}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

We thank the authors of [CoTracker](https://github.com/facebookresearch/co-tracker), [TAPIR](https://github.com/google-deepmind/tapnet), and [DINOv2](https://github.com/facebookresearch/dinov2) for their excellent work.

## Contact

For questions or issues, please open a [GitHub Issue](https://github.com/re-tracker/ReTracker/issues).
