# SAM2 + ReTracker Joint Segmentation Eval (DAVIS2016)

This folder evaluates:

- **SAM2 baseline**: propagate from the first-frame mask
- **SAM2 + ReTracker**: run `Samv2JointEngine` to fuse masks with point tracks and (optionally) reseed SAM2

## 1) Install SAM2 extension env

```bash
bash third_party/extensions/samv2/setup.sh
bash third_party/extensions/samv2/setup_env.sh
```

## 2) Download DAVIS2016

```bash
bash scripts/tools/download_davis2016.sh data/davis2016
```

Expected:
`data/davis2016/DAVIS/JPEGImages/480p/...`

## 3) Run eval

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2016.py \
  --davis-root data/davis2016/DAVIS \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt
```

Recommended (more conservative) settings:

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2016.py \
  --davis-root data/davis2016/DAVIS \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt \
  --no-warp-or --bbox-crop
```

For more aggressive false-positive suppression, try:

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2016.py \
  --davis-root data/davis2016/DAVIS \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt \
  --no-warp-or --dist-gate --dist-thr 25
```

If you want a stronger (but slower) joint method, enable per-frame point-driven
SAM2 image refinement:

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2016.py \
  --davis-root data/davis2016/DAVIS \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt \
  --no-warp-or --image-refine
```

To match the app's behavior (SAM2 auto mask on frame 0), add:

```bash
  --init sam2_auto_largest
```

Outputs:
- `outputs/samv2_joint_eval/davis2016/metrics.json`
- overlays for top-improved sequences under `outputs/samv2_joint_eval/davis2016/vis/`

## DAVIS2017 (harder, multi-object)

DAVIS2017 is more challenging than DAVIS2016 (multi-object VOS). We evaluate it
in the standard semi-supervised protocol (first-frame GT), but **per object**
using the existing single-object `Samv2JointEngine`.

Download:

```bash
bash scripts/tools/download_davis2017.sh data/davis2017
```

Eval (val split):

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2017.py \
  --davis-root data/davis2017/DAVIS \
  --split val \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt
```

## Compare SAM2 auto-init vs ours auto-init

On DAVIS (with GT available), you can also compare a **naive SAM2 auto-init baseline**
(`sam2_auto_largest`) against a more foreground-biased init (`sam2_auto_foreground`) +
ReTracker fusion:

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2016.py \
  --davis-root data/davis2016/DAVIS \
  --baseline-init sam2_auto_largest \
  --init sam2_auto_foreground \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt \
  --topk 3 --poor-thr 1.0
```

### Rank by point support (for debugging fusion)

If you want to find cases where the joint method increases the fraction of tracked
points that fall inside the mask, run:

```bash
conda run -n samv2_retracker_env python experiments/samv2_joint_eval/eval_davis2016.py \
  --davis-root data/davis2016/DAVIS \
  --retracker-ckpt /path/to/retracker.ckpt \
  --sam2-ckpt weights/sam2/sam2.1_hiera_small.pt \
  --rank-by support --poor-thr 0.97 --topk 3
```
