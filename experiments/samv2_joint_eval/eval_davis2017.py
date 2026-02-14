#!/usr/bin/env python3
"""Evaluate SAM2 vs SAM2+ReTracker on DAVIS2017 (val/train split).

DAVIS2017 is *multi-object* video object segmentation. To keep integration simple,
we evaluate **each object independently** using the existing single-object
`Samv2JointEngine`:

- Baseline: SAM2 propagation from the object GT mask on frame 0.
- Joint: SAM2 + ReTracker fusion from the same GT init.

Metrics:
- J: mean IoU over frames
- F: mean boundary F-measure over frames
- J&F: (J + F) / 2
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from experiments.benchmark.core.mosaic import MosaicInput, compose_mosaic_mp4
from experiments.samv2_joint_eval.davis_metrics import mean_boundary_f_video, mean_iou_video
from experiments.samv2_joint_eval.eval_davis2016 import (
    load_frames_rgb,
    overlay_video,
    overlay_video_with_points,
)
from retracker.apps.config.samv2_joint_config import Samv2JointConfig
from retracker.apps.runtime.samv2_joint_engine import Samv2JointEngine
from retracker.utils.rich_utils import CONSOLE


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DAVIS2017 eval: SAM2 baseline vs SAM2+ReTracker joint engine (multi-object, per-object eval)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--davis-root", type=str, default="data/davis2017/DAVIS", help="Path to DAVIS/ root")
    p.add_argument("--split", type=str, default="val", choices=["val", "train"], help="ImageSets/2017 split")

    p.add_argument("--retracker-ckpt", type=str, required=True, help="ReTracker checkpoint path")
    p.add_argument("--retracker-device", type=str, default="auto", help="ReTracker device")

    p.add_argument("--sam2-ckpt", type=str, required=True, help="SAM2 checkpoint path (.pt)")
    p.add_argument("--sam2-model-cfg", type=str, default="configs/sam2.1/sam2.1_hiera_s.yaml", help="SAM2 hydra cfg")
    p.add_argument("--sam2-device", type=str, default="cuda", help="SAM2 device")

    p.add_argument("--bound-th", type=float, default=0.008, help="Boundary tolerance for DAVIS F metric")
    p.add_argument("--poor-thr", type=float, default=0.7, help="Only visualize objects with baseline J&F below this")
    p.add_argument(
        "--rank-by",
        type=str,
        default="jf",
        choices=["jf", "iou"],
        help="How to rank objects for visualization (J&F delta or J delta).",
    )
    p.add_argument("--topk", type=int, default=5, help="How many improved objects to visualize")
    p.add_argument("--max-seqs", type=int, default=None, help="Optional limit on number of sequences")
    p.add_argument("--max-frames", type=int, default=None, help="Optional limit on frames per sequence")
    p.add_argument("--max-objects", type=int, default=None, help="Optional limit on objects per sequence (largest first)")
    p.add_argument("--seq", type=str, default=None, help="Only run a single DAVIS sequence")

    p.add_argument("--support-thr", type=float, default=0.6, help="Support threshold for reseed trigger")
    p.add_argument("--vis-score-thr", type=float, default=0.5, help="ReTracker visibility score threshold")
    p.add_argument("--max-refines", type=int, default=3, help="Max reseed events per object")

    p.add_argument(
        "--query-strategy",
        type=str,
        default=None,
        choices=["segmentation", "segmentation_fps", "sift"],
        help="Override fusion.query_strategy (how to sample query points on frame 0)",
    )
    p.add_argument(
        "--warp-or",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_warp_or",
    )
    p.add_argument(
        "--warp-and",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_warp_and",
    )
    p.add_argument(
        "--warp-init",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_warp_init",
    )

    p.add_argument("--out-dir", type=str, default="outputs/samv2_joint_eval/davis2017", help="Output directory")
    p.add_argument("--fps", type=int, default=10, help="Visualization FPS")
    return p.parse_args()


def read_split(davis_root: Path, split: str) -> list[str]:
    split_path = davis_root / "ImageSets" / "2017" / f"{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing split file: {split_path}")
    seqs = [ln.strip() for ln in split_path.read_text().splitlines() if ln.strip()]
    if not seqs:
        raise RuntimeError(f"Empty split: {split_path}")
    return seqs


def load_masks_indexed(ann_dir: Path, frame_names: list[str], *, max_frames: Optional[int] = None) -> np.ndarray:
    if max_frames is not None:
        frame_names = frame_names[: int(max_frames)]
    masks = []
    for name in frame_names:
        p = ann_dir / f"{name}.png"
        if not p.is_file():
            raise RuntimeError(f"Missing mask: {p}")
        im = Image.open(str(p))
        arr = np.asarray(im)
        # DAVIS2017 masks are palette images; `np.array(PIL.Image)` returns indices.
        if arr.ndim != 2:
            raise ValueError(f"Expected indexed mask (H,W), got {arr.shape} for {p}")
        masks.append(arr.astype(np.uint8, copy=False))
    return np.stack(masks, axis=0).astype(np.uint8, copy=False)


def main() -> None:
    args = parse_args()

    davis_root = Path(args.davis_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs = read_split(davis_root, args.split)
    if args.seq:
        seqs = [str(args.seq)]
    if args.max_seqs is not None:
        seqs = seqs[: int(args.max_seqs)]

    cfg = Samv2JointConfig()
    cfg.retracker.ckpt_path = str(Path(args.retracker_ckpt).expanduser().resolve())
    cfg.retracker.device = str(args.retracker_device)
    cfg.retracker.fast_start = True
    # Eval stability: disable AMP to avoid dtype issues in some torch.linalg ops.
    cfg.retracker.use_amp = False
    cfg.retracker.dtype = "fp32"

    cfg.sam2.ckpt_path = str(Path(args.sam2_ckpt).expanduser().resolve())
    cfg.sam2.model_cfg = str(args.sam2_model_cfg)
    cfg.sam2.device = str(args.sam2_device)

    cfg.fusion.support_thr = float(args.support_thr)
    cfg.fusion.vis_score_thr = float(args.vis_score_thr)
    cfg.fusion.max_refines = int(args.max_refines)

    if args.query_strategy is not None:
        cfg.fusion.query_strategy = str(args.query_strategy)
    if args.warp_or is not None:
        cfg.fusion.enable_warp_or = bool(args.warp_or)
    if args.warp_and is not None:
        cfg.fusion.enable_warp_and = bool(args.warp_and)
    if args.warp_init is not None:
        cfg.fusion.enable_warp_init = bool(args.warp_init)

    engine = Samv2JointEngine(cfg)
    device = engine.tracker.config.device

    results: list[dict] = []
    t_start = time.time()
    bound_th = float(args.bound_th)

    for seq in seqs:
        frames_dir = davis_root / "JPEGImages" / "480p" / seq
        ann_dir = davis_root / "Annotations" / "480p" / seq
        if not frames_dir.is_dir() or not ann_dir.is_dir():
            CONSOLE.print(f"[yellow]Skip missing seq:[/] {seq}")
            continue

        frames_rgb, frame_names = load_frames_rgb(frames_dir, max_frames=args.max_frames)
        gt_idx = load_masks_indexed(ann_dir, frame_names, max_frames=args.max_frames)

        # Object IDs present on frame 0 (exclude background 0). Sort by area (largest first).
        obj_ids = [int(x) for x in np.unique(gt_idx[0]).tolist() if int(x) != 0]
        if not obj_ids:
            CONSOLE.print(f"[yellow]Skip empty GT seq:[/] {seq}")
            continue

        areas0 = []
        for oid in obj_ids:
            areas0.append(int(np.count_nonzero(gt_idx[0] == oid)))
        obj_ids = [oid for _, oid in sorted(zip(areas0, obj_ids), key=lambda t: t[0], reverse=True)]
        if args.max_objects is not None:
            obj_ids = obj_ids[: int(args.max_objects)]

        video = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).contiguous().float().unsqueeze(0)
        video = video.to(device, non_blocking=True)

        for oid in obj_ids:
            gt_obj = (gt_idx == int(oid))
            out = engine.run(
                video=video,
                frames_rgb_uint8=frames_rgb,
                sam2_video_path=str(frames_dir),
                init_mask0=gt_obj[0],
            )

            j_base = mean_iou_video(out.masks_baseline, gt_obj)
            j_joint = mean_iou_video(out.masks_joint, gt_obj)
            j_delta = float(j_joint - j_base)
            f_base = mean_boundary_f_video(out.masks_baseline, gt_obj, bound_th=bound_th)
            f_joint = mean_boundary_f_video(out.masks_joint, gt_obj, bound_th=bound_th)
            f_delta = float(f_joint - f_base)
            jf_base = float(0.5 * (j_base + f_base))
            jf_joint = float(0.5 * (j_joint + f_joint))
            jf_delta = float(jf_joint - jf_base)

            results.append(
                {
                    "seq": seq,
                    "obj_id": int(oid),
                    "frames": int(frames_rgb.shape[0]),
                    "j_sam2": float(j_base),
                    "j_joint": float(j_joint),
                    "j_delta": float(j_delta),
                    "f_sam2": float(f_base),
                    "f_joint": float(f_joint),
                    "f_delta": float(f_delta),
                    "jf_sam2": float(jf_base),
                    "jf_joint": float(jf_joint),
                    "jf_delta": float(jf_delta),
                    "refines": int(len(out.refine_events)),
                }
            )

            CONSOLE.print(
                f"{seq:>16s}#{int(oid):02d}  "
                f"J&F={jf_base:.3f}->{jf_joint:.3f} ({jf_delta:+.3f})  "
                f"J={j_base:.3f}->{j_joint:.3f} ({j_delta:+.3f})  "
                f"F={f_base:.3f}->{f_joint:.3f} ({f_delta:+.3f})"
            )

    elapsed = time.time() - t_start
    CONSOLE.print(f"[green]Done.[/] objects={len(results)}  time={elapsed:.1f}s")

    # Rank + select visualization candidates.
    if args.rank_by == "iou":
        results_sorted = sorted(results, key=lambda r: (r.get("j_delta", 0.0), -r.get("j_sam2", 0.0)), reverse=True)
        poor_key = "j_sam2"
        delta_key = "j_delta"
    else:
        results_sorted = sorted(
            results, key=lambda r: (r.get("jf_delta", 0.0), -r.get("jf_sam2", 0.0)), reverse=True
        )
        poor_key = "jf_sam2"
        delta_key = "jf_delta"

    poor_thr = float(args.poor_thr)
    candidates = [r for r in results_sorted if float(r.get(poor_key, 0.0)) < poor_thr and float(r.get(delta_key, 0.0)) > 0.0]
    topk = candidates[: int(args.topk)] if int(args.topk) > 0 else []

    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    for r in topk:
        seq = str(r["seq"])
        oid = int(r["obj_id"])
        frames_dir = davis_root / "JPEGImages" / "480p" / seq
        ann_dir = davis_root / "Annotations" / "480p" / seq
        frames_rgb, frame_names = load_frames_rgb(frames_dir, max_frames=args.max_frames)
        gt_idx = load_masks_indexed(ann_dir, frame_names, max_frames=args.max_frames)
        gt_obj = (gt_idx == int(oid))

        video = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).contiguous().float().unsqueeze(0)
        video = video.to(device, non_blocking=True)
        out = engine.run(
            video=video,
            frames_rgb_uint8=frames_rgb,
            sam2_video_path=str(frames_dir),
            init_mask0=gt_obj[0],
        )

        obj_dir = vis_dir / seq / f"obj{oid:02d}"
        obj_dir.mkdir(parents=True, exist_ok=True)
        gt_mp4 = obj_dir / "gt.mp4"
        sam2_mp4 = obj_dir / "sam2.mp4"
        joint_mp4 = obj_dir / "joint.mp4"

        overlay_video(frames_rgb, gt_obj, out_mp4=gt_mp4, fps=int(args.fps), color_rgb=(255, 255, 255))
        overlay_video_with_points(
            frames_rgb,
            out.masks_baseline,
            out.tracks_xy,
            out.vis_scores,
            vis_thr=float(args.vis_score_thr),
            num_pos_points=int(out.num_pos_points),
            num_neg_points=int(out.num_neg_points),
            out_mp4=sam2_mp4,
            fps=int(args.fps),
            mask_color_rgb=(255, 0, 0),
        )
        overlay_video_with_points(
            frames_rgb,
            out.masks_joint,
            out.tracks_xy,
            out.vis_scores,
            vis_thr=float(args.vis_score_thr),
            num_pos_points=int(out.num_pos_points),
            num_neg_points=int(out.num_neg_points),
            out_mp4=joint_mp4,
            fps=int(args.fps),
            mask_color_rgb=(0, 255, 0),
        )

        compose_mosaic_mp4(
            [
                MosaicInput(label="GT", video_path=gt_mp4),
                MosaicInput(label=f"SAM2 J&F={r.get('jf_sam2', 0.0):.3f}", video_path=sam2_mp4),
                MosaicInput(label=f"Joint J&F={r.get('jf_joint', 0.0):.3f}", video_path=joint_mp4),
            ],
            out_mp4=obj_dir / "mosaic.mp4",
            cols=3,
            fps=float(args.fps),
        )

    def _mean(key: str) -> float:
        vals = [float(r.get(key, 0.0)) for r in results]
        if not vals:
            return 0.0
        return float(np.mean(np.asarray(vals, dtype=np.float32)))

    summary = {
        "objects": int(len(results)),
        "sequences": int(len({str(r["seq"]) for r in results})),
        "bound_th": float(bound_th),
        "mean_j_sam2": _mean("j_sam2"),
        "mean_j_joint": _mean("j_joint"),
        "mean_f_sam2": _mean("f_sam2"),
        "mean_f_joint": _mean("f_joint"),
        "mean_jf_sam2": _mean("jf_sam2"),
        "mean_jf_joint": _mean("jf_joint"),
    }
    summary["delta_mean_j"] = float(summary["mean_j_joint"] - summary["mean_j_sam2"])
    summary["delta_mean_f"] = float(summary["mean_f_joint"] - summary["mean_f_sam2"])
    summary["delta_mean_jf"] = float(summary["mean_jf_joint"] - summary["mean_jf_sam2"])

    CONSOLE.print(
        "[bold cyan]Summary[/]  "
        f"J&F={summary['mean_jf_sam2']:.4f}->{summary['mean_jf_joint']:.4f} ({summary['delta_mean_jf']:+.4f})  "
        f"J={summary['mean_j_sam2']:.4f}->{summary['mean_j_joint']:.4f} ({summary['delta_mean_j']:+.4f})  "
        f"F={summary['mean_f_sam2']:.4f}->{summary['mean_f_joint']:.4f} ({summary['delta_mean_f']:+.4f})"
    )

    metrics = {
        "config": asdict(cfg),
        "davis_root": str(davis_root),
        "split": str(args.split),
        "summary": summary,
        "results": results_sorted,
        "poor_thr": float(poor_thr),
        "topk": topk,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    CONSOLE.print(f"[green]Wrote:[/] {out_dir / 'metrics.json'}")


if __name__ == "__main__":  # pragma: no cover
    main()

