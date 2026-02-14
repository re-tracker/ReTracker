# SAMv2 (Meta SAM2) Extension

This extension integrates Meta's **SAM2 (video segment anything)** into the
ReTracker repo as an **optional** dependency.

Design goals:
- Keep SAM2 out of the core `retracker` install/import path.
- Provide a reproducible setup via a pinned vendor checkout + a dedicated conda env.

## What gets installed where

- Vendor code (git clone): `third_party/extensions/samv2/vendor/sam2/`
- Checkpoints (download manually or via env var): `weights/sam2/` (gitignored)
- Conda env (clone of `retracker_env`): `samv2_retracker_env`

## Setup

1) Clone SAM2 repo into this workspace:

```bash
bash third_party/extensions/samv2/setup.sh
```

2) Create conda env (clone from `retracker_env`) and install deps:

```bash
bash third_party/extensions/samv2/setup_env.sh
```

Tip: for a clean base env focused on most non-SAM demos first, run:

```bash
bash scripts/tools/install_demo_deps.sh
```

## Smoke test

After setup, run:

```bash
conda run -n samv2_retracker_env python third_party/extensions/samv2/smoke_test.py
```

Expected outputs:
- `outputs/samv2_smoke/overlay.mp4`

## Notes

- If you previously set `CONDA_OVERRIDE_CUDA` for conda package solving, **unset it**
  before running inference (it can make PyTorch report "No CUDA GPUs are available").
- Upstream repo: `https://github.com/facebookresearch/sam2`
- Pin a known-good commit by setting `SAM2_COMMIT=...` when running `setup.sh`.
- We intentionally do **not** auto-download checkpoints by default because
  URLs may change. If you want scripted download, set `SAM2_CKPT_URL` and
  (optionally) `SAM2_CKPT_NAME` in `setup.sh`.
