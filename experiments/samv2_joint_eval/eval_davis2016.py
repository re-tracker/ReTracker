#!/usr/bin/env python3
"""Evaluate SAM2 vs SAM2+ReTracker on DAVIS2016 (val split).

Metrics:
- J: mean IoU over frames (single-object masks).
- F: mean boundary F-measure over frames.
- J&F: (J + F) / 2.

Notes:
- By default we use the *GT mask on frame 0* as the initial prompt for SAM2.
  This isolates video propagation / tracking quality (instead of object discovery).
- To find "bad SAM2" cases, we filter sequences where baseline mIoU < --poor-thr.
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

from experiments.benchmark.core.mosaic import MosaicInput, compose_mosaic_mp4
from experiments.samv2_joint_eval.davis_metrics import mean_boundary_f_video
from retracker.apps.config.samv2_joint_config import Samv2JointConfig
from retracker.apps.runtime.samv2_joint_engine import Samv2JointEngine, _select_foreground_mask
from retracker.utils.rich_utils import CONSOLE


def _require_cv2():
    try:
        import cv2  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModuleNotFoundError("OpenCV (cv2) is required for DAVIS2016 eval.") from exc
    return cv2


def _require_imageio():
    try:
        import imageio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModuleNotFoundError("imageio is required for DAVIS2016 eval visualization.") from exc
    return imageio


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DAVIS2016 eval: SAM2 baseline vs SAM2+ReTracker joint engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--davis-root", type=str, default="data/davis2016/DAVIS", help="Path to DAVIS/ root")
    p.add_argument("--split", type=str, default="val", choices=["val", "train"], help="ImageSets/2016 split")

    p.add_argument("--retracker-ckpt", type=str, required=True, help="ReTracker checkpoint path")
    p.add_argument("--retracker-device", type=str, default="auto", help="ReTracker device")

    p.add_argument("--sam2-ckpt", type=str, required=True, help="SAM2 checkpoint path (.pt)")
    p.add_argument("--sam2-model-cfg", type=str, default="configs/sam2.1/sam2.1_hiera_s.yaml", help="SAM2 hydra cfg")
    p.add_argument("--sam2-device", type=str, default="cuda", help="SAM2 device")

    p.add_argument("--poor-thr", type=float, default=0.6, help="Only visualize sequences with baseline mIoU below this")
    p.add_argument(
        "--bound-th",
        type=float,
        default=0.008,
        help="Boundary tolerance for DAVIS F metric (fraction of image diagonal).",
    )
    p.add_argument(
        "--rank-by",
        type=str,
        default="jf",
        choices=["iou", "jf", "support"],
        help="How to rank sequences for visualization (J delta / J&F delta / point-support delta).",
    )
    p.add_argument("--topk", type=int, default=5, help="How many improved sequences to visualize")
    p.add_argument("--max-seqs", type=int, default=None, help="Optional limit on number of sequences")
    p.add_argument("--max-frames", type=int, default=None, help="Optional limit on number of frames per sequence")
    p.add_argument("--seq", type=str, default=None, help="Only run a single DAVIS sequence (overrides --max-seqs)")

    p.add_argument(
        "--init",
        type=str,
        default="gt",
        choices=["gt", "sam2_auto_largest", "sam2_auto_foreground", "sam2_auto_best_iou"],
        help=(
            "How to choose the initial mask on frame 0. "
            "`gt` uses DAVIS annotations; `sam2_auto_largest` picks the largest SAM2 auto mask; "
            "`sam2_auto_foreground` picks a foreground-looking SAM2 auto mask (heuristic); "
            "`sam2_auto_best_iou` picks the SAM2 auto mask with best IoU vs GT on frame 0 (oracle init)."
        ),
    )
    p.add_argument(
        "--baseline-init",
        type=str,
        default=None,
        choices=["gt", "sam2_auto_largest", "sam2_auto_foreground", "sam2_auto_best_iou"],
        help=(
            "Optional: init mode for the SAM2 baseline run. When set, baseline mIoU is computed using this init, "
            "while the joint method uses --init."
        ),
    )

    p.add_argument("--disable-reseed", action="store_true", help="Disable SAM2 reseed logic")
    p.add_argument("--support-thr", type=float, default=0.6, help="Support threshold for reseed trigger")
    p.add_argument(
        "--fuse-support-thr",
        type=float,
        default=None,
        help="Override fusion.fuse_support_thr (skip fusion when SAM2 agrees with points)",
    )
    p.add_argument(
        "--prior-support-thr",
        type=float,
        default=None,
        help="Override fusion.prior_support_thr (min support to trust warped prior)",
    )
    p.add_argument(
        "--leak-area-ratio",
        type=float,
        default=None,
        help="Override fusion.leak_area_ratio_thr (detect SAM2 leakage vs prior)",
    )
    p.add_argument(
        "--miss-area-ratio",
        type=float,
        default=None,
        help="Override fusion.miss_area_ratio_thr (detect SAM2 missing vs prior)",
    )
    p.add_argument(
        "--score-area-weight",
        type=float,
        default=None,
        help="Override fusion.score_area_weight (area penalty in candidate scoring)",
    )
    p.add_argument(
        "--score-change-weight",
        type=float,
        default=None,
        help="Override fusion.score_change_weight (penalize deviation from SAM2 baseline in candidate scoring)",
    )
    p.add_argument(
        "--score-switch-margin",
        type=float,
        default=None,
        help="Override fusion.score_switch_margin (require margin to switch away from SAM2 baseline)",
    )
    p.add_argument("--vis-score-thr", type=float, default=0.5, help="ReTracker visibility score threshold")
    p.add_argument("--max-refines", type=int, default=3, help="Max reseed events per sequence")
    p.add_argument(
        "--query-strategy",
        type=str,
        default=None,
        choices=["segmentation", "segmentation_fps", "sift"],
        help="Override fusion.query_strategy (how to sample query points on frame 0)",
    )
    p.add_argument("--neg-points", type=int, default=None, help="Override fusion.num_neg_points (0 disables)")
    p.add_argument("--neg-box-pad", type=int, default=None, help="Override fusion.neg_box_pad")
    p.add_argument("--neg-min-dist", type=int, default=None, help="Override fusion.neg_min_dist_px")
    p.add_argument("--neg-leak-thr", type=float, default=None, help="Override fusion.neg_leak_thr")
    p.add_argument("--neg-leak-weight", type=float, default=None, help="Override fusion.neg_leak_weight")
    p.add_argument("--close-ks", type=int, default=None, help="Override fusion.close_ks (0 disables)")
    p.add_argument("--open-ks", type=int, default=None, help="Override fusion.open_ks (0 disables)")
    p.add_argument("--min-area", type=int, default=None, help="Override fusion.min_area (0 disables)")
    p.add_argument("--cc-min-points", type=int, default=None, help="Override fusion.cc_min_points")
    p.add_argument("--cc-max-dist", type=float, default=None, help="Override fusion.cc_max_dist_px")
    p.add_argument(
        "--cc-mode",
        type=str,
        default=None,
        choices=["filter", "select"],
        help="Override fusion.cc_mode (how to handle multi-component masks)",
    )
    p.add_argument(
        "--warp-or",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_warp_or (use warped previous joint mask as an OR prior)",
    )
    p.add_argument(
        "--warp-and",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_warp_and (use warped previous joint mask as an AND prior)",
    )
    p.add_argument(
        "--warp-init",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_warp_init (use warped init mask as a stable prior)",
    )
    p.add_argument(
        "--prior-gain-thr",
        type=float,
        default=None,
        help="Override fusion.prior_gain_thr (missing trigger when prior support beats baseline)",
    )
    p.add_argument(
        "--warp-and-area-ratio",
        type=float,
        default=None,
        help="Override fusion.warp_and_area_ratio_thr",
    )
    p.add_argument(
        "--bbox-crop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_point_bbox_crop (crop masks to point bbox when SAM2 leaks)",
    )
    p.add_argument("--bbox-pad", type=int, default=None, help="Override fusion.point_bbox_pad")
    p.add_argument("--bbox-crop-ratio", type=float, default=None, help="Override fusion.bbox_crop_ratio_thr")
    p.add_argument(
        "--dist-gate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_point_dist_gate (keep pixels close to tracked points)",
    )
    p.add_argument("--dist-thr", type=float, default=None, help="Override fusion.point_dist_thr_px")
    p.add_argument(
        "--image-refine",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fusion.enable_image_refine (run SAM2 image predictor using tracked points)",
    )
    p.add_argument("--image-refine-every", type=int, default=None, help="Override fusion.image_refine_every")
    p.add_argument(
        "--image-refine-support-gain",
        type=float,
        default=None,
        help="Override fusion.image_refine_support_gain",
    )
    p.add_argument(
        "--image-refine-support-drop-tol",
        type=float,
        default=None,
        help="Override fusion.image_refine_support_drop_tol",
    )
    p.add_argument(
        "--image-refine-area-ratio",
        type=float,
        default=None,
        help="Override fusion.image_refine_area_ratio",
    )

    p.add_argument("--out-dir", type=str, default="outputs/samv2_joint_eval/davis2016", help="Output directory")
    p.add_argument("--fps", type=int, default=10, help="Visualization FPS")
    return p.parse_args()


def read_split(davis_root: Path, split: str) -> list[str]:
    """Read DAVIS sequence names for a split.

    Supports multiple DAVIS folder layouts:
    - Official DAVIS2016: `ImageSets/2016/{split}.txt` with one sequence name per line.
    - Legacy `davis.zip` layout: `ImageSets/480p/{split}.txt` with per-frame image/mask path pairs.
    """
    split_path = davis_root / "ImageSets" / "2016" / f"{split}.txt"
    if split_path.is_file():
        seqs = [ln.strip() for ln in split_path.read_text().splitlines() if ln.strip()]
        if not seqs:
            raise RuntimeError(f"Empty split: {split_path}")
        return seqs

    legacy_path = davis_root / "ImageSets" / "480p" / f"{split}.txt"
    if not legacy_path.is_file():
        raise FileNotFoundError(f"Missing split file (tried {split_path} and {legacy_path})")

    seqs: list[str] = []
    seen: set[str] = set()
    for ln in legacy_path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if not parts:
            continue
        # Example: /JPEGImages/480p/blackswan/00000.jpg
        img_rel = parts[0].lstrip("/")
        try:
            seq = Path(img_rel).parts[-2]
        except Exception:
            continue
        if seq not in seen:
            seen.add(seq)
            seqs.append(seq)

    if not seqs:
        raise RuntimeError(f"Failed to parse any sequences from: {legacy_path}")
    return seqs


def load_frames_rgb(seq_dir: Path, *, max_frames: Optional[int] = None) -> tuple[np.ndarray, list[str]]:
    cv2 = _require_cv2()
    jpgs = sorted([p for p in seq_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg'}])
    if max_frames is not None:
        jpgs = jpgs[: int(max_frames)]
    if not jpgs:
        raise RuntimeError(f"No frames found in: {seq_dir}")

    frames = []
    names = []
    for p in jpgs:
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {p}")
        frames.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        names.append(p.stem)
    return np.stack(frames, axis=0).astype(np.uint8), names


def load_masks_bool(ann_dir: Path, frame_names: list[str], *, max_frames: Optional[int] = None) -> np.ndarray:
    cv2 = _require_cv2()
    if max_frames is not None:
        frame_names = frame_names[: int(max_frames)]
    masks = []
    for name in frame_names:
        p = ann_dir / f"{name}.png"
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"Failed to read mask: {p}")
        masks.append((m > 0))
    return np.stack(masks, axis=0).astype(bool)


def largest_mask(masks: list[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("No masks provided.")
    areas = [int(np.asarray(m).astype(bool).sum()) for m in masks]
    return np.asarray(masks[int(np.argmax(np.asarray(areas)))]).astype(bool)


def mean_iou_video(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = np.asarray(pred).astype(bool)
    gt_b = np.asarray(gt).astype(bool)
    if pred_b.shape != gt_b.shape:
        raise ValueError(f"pred and gt shapes must match, got {pred_b.shape} vs {gt_b.shape}")
    t = int(pred_b.shape[0])
    ious = []
    for i in range(t):
        inter = int(np.logical_and(pred_b[i], gt_b[i]).sum())
        union = int(np.logical_or(pred_b[i], gt_b[i]).sum())
        ious.append(1.0 if union == 0 else (float(inter) / float(union)))
    return float(np.mean(np.asarray(ious, dtype=np.float32)))


def mean_support(stats: list[dict], key: str) -> float:
    vals = [float(s.get(key, 0.0)) for s in stats if bool(s.get("points_reliable", False))]
    if not vals:
        return 0.0
    return float(np.mean(np.asarray(vals, dtype=np.float32)))


def overlay_video_with_points(
    frames_rgb: np.ndarray,
    masks_bool: np.ndarray,
    tracks_xy: np.ndarray,
    vis_scores: np.ndarray,
    *,
    vis_thr: float,
    num_pos_points: int,
    num_neg_points: int,
    out_mp4: Path,
    fps: int,
    mask_color_rgb=(0, 255, 0),
    point_color_rgb=(255, 0, 0),
    neg_point_color_rgb=(0, 128, 255),
) -> None:
    """Overlay masks + points on a video."""
    cv2 = _require_cv2()
    imageio = _require_imageio()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_mp4), fps=int(fps))
    try:
        for t in range(int(frames_rgb.shape[0])):
            frame = frames_rgb[t].copy()
            mask = np.asarray(masks_bool[t]).astype(bool, copy=False)

            if mask.any():
                overlay = np.zeros_like(frame)
                overlay[mask] = np.asarray(mask_color_rgb, dtype=np.uint8)
                frame = (frame.astype(np.float32) * 0.55 + overlay.astype(np.float32) * 0.45).clip(0, 255).astype(np.uint8)

                # Contour
                m_u8 = (mask.astype(np.uint8) * 255)
                contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cv2.drawContours(frame, contours, -1, (255, 255, 0), thickness=2)

            pts = np.asarray(tracks_xy[t], dtype=np.float32)
            vis = np.asarray(vis_scores[t], dtype=np.float32) >= float(vis_thr)
            n_pos = int(max(0, num_pos_points))
            n_neg = int(max(0, num_neg_points))
            if n_pos > 0:
                for x, y in pts[:n_pos][vis[:n_pos]].tolist():
                    cv2.circle(frame, (int(round(x)), int(round(y))), 2, point_color_rgb, thickness=-1)
            else:
                for x, y in pts[vis].tolist():
                    cv2.circle(frame, (int(round(x)), int(round(y))), 2, point_color_rgb, thickness=-1)
            if n_neg > 0:
                start = n_pos
                end = min(int(pts.shape[0]), n_pos + n_neg)
                for x, y in pts[start:end][vis[start:end]].tolist():
                    cv2.circle(frame, (int(round(x)), int(round(y))), 2, neg_point_color_rgb, thickness=-1)

            writer.append_data(frame)
    finally:
        writer.close()


def overlay_video(frames_rgb: np.ndarray, masks_bool: np.ndarray, *, out_mp4: Path, fps: int, color_rgb=(0, 255, 0)) -> None:
    imageio = _require_imageio()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_mp4), fps=int(fps))
    try:
        for t in range(int(frames_rgb.shape[0])):
            frame = frames_rgb[t].copy()
            mask = masks_bool[t]
            if mask.any():
                overlay = np.zeros_like(frame)
                overlay[mask] = np.asarray(color_rgb, dtype=np.uint8)
                frame = (frame.astype(np.float32) * 0.55 + overlay.astype(np.float32) * 0.45).clip(0, 255).astype(np.uint8)
            writer.append_data(frame)
    finally:
        writer.close()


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

    cfg.fusion.enable_reseed = not bool(args.disable_reseed)
    cfg.fusion.support_thr = float(args.support_thr)
    if args.fuse_support_thr is not None:
        cfg.fusion.fuse_support_thr = float(args.fuse_support_thr)
    if args.prior_support_thr is not None:
        cfg.fusion.prior_support_thr = float(args.prior_support_thr)
    if args.leak_area_ratio is not None:
        cfg.fusion.leak_area_ratio_thr = float(args.leak_area_ratio)
    if args.miss_area_ratio is not None:
        cfg.fusion.miss_area_ratio_thr = float(args.miss_area_ratio)
    if args.score_area_weight is not None:
        cfg.fusion.score_area_weight = float(args.score_area_weight)
    if args.score_change_weight is not None:
        cfg.fusion.score_change_weight = float(args.score_change_weight)
    if args.score_switch_margin is not None:
        cfg.fusion.score_switch_margin = float(args.score_switch_margin)
    cfg.fusion.vis_score_thr = float(args.vis_score_thr)
    cfg.fusion.max_refines = int(args.max_refines)
    if args.query_strategy is not None:
        cfg.fusion.query_strategy = str(args.query_strategy)
    if args.neg_points is not None:
        cfg.fusion.num_neg_points = int(args.neg_points)
    if args.neg_box_pad is not None:
        cfg.fusion.neg_box_pad = int(args.neg_box_pad)
    if args.neg_min_dist is not None:
        cfg.fusion.neg_min_dist_px = int(args.neg_min_dist)
    if args.neg_leak_thr is not None:
        cfg.fusion.neg_leak_thr = float(args.neg_leak_thr)
    if args.neg_leak_weight is not None:
        cfg.fusion.neg_leak_weight = float(args.neg_leak_weight)
    if args.close_ks is not None:
        cfg.fusion.close_ks = int(args.close_ks)
    if args.open_ks is not None:
        cfg.fusion.open_ks = int(args.open_ks)
    if args.min_area is not None:
        cfg.fusion.min_area = int(args.min_area)
    if args.cc_min_points is not None:
        cfg.fusion.cc_min_points = int(args.cc_min_points)
    if args.cc_max_dist is not None:
        cfg.fusion.cc_max_dist_px = float(args.cc_max_dist)
    if args.cc_mode is not None:
        cfg.fusion.cc_mode = str(args.cc_mode)
    if args.warp_or is not None:
        cfg.fusion.enable_warp_or = bool(args.warp_or)
    if args.warp_and is not None:
        cfg.fusion.enable_warp_and = bool(args.warp_and)
    if args.warp_init is not None:
        cfg.fusion.enable_warp_init = bool(args.warp_init)
    if args.prior_gain_thr is not None:
        cfg.fusion.prior_gain_thr = float(args.prior_gain_thr)
    if args.warp_and_area_ratio is not None:
        cfg.fusion.warp_and_area_ratio_thr = float(args.warp_and_area_ratio)
    if args.bbox_crop is not None:
        cfg.fusion.enable_point_bbox_crop = bool(args.bbox_crop)
    if args.bbox_pad is not None:
        cfg.fusion.point_bbox_pad = int(args.bbox_pad)
    if args.bbox_crop_ratio is not None:
        cfg.fusion.bbox_crop_ratio_thr = float(args.bbox_crop_ratio)
    if args.dist_gate is not None:
        cfg.fusion.enable_point_dist_gate = bool(args.dist_gate)
    if args.dist_thr is not None:
        cfg.fusion.point_dist_thr_px = float(args.dist_thr)
    if args.image_refine is not None:
        cfg.fusion.enable_image_refine = bool(args.image_refine)
    if args.image_refine_every is not None:
        cfg.fusion.image_refine_every = int(args.image_refine_every)
    if args.image_refine_support_gain is not None:
        cfg.fusion.image_refine_support_gain = float(args.image_refine_support_gain)
    if args.image_refine_support_drop_tol is not None:
        cfg.fusion.image_refine_support_drop_tol = float(args.image_refine_support_drop_tol)
    if args.image_refine_area_ratio is not None:
        cfg.fusion.image_refine_area_ratio = float(args.image_refine_area_ratio)

    engine = Samv2JointEngine(cfg)
    device = engine.tracker.config.device

    results = []
    t_start = time.time()
    bound_th = float(args.bound_th)

    def _choose_init_mask(
        mode: str,
        *,
        frame0_rgb: np.ndarray,
        gt0: np.ndarray,
        hw: tuple[int, int],
    ) -> Optional[np.ndarray]:
        if mode == "gt":
            return gt0
        cand = engine.sam2.auto_segment_first_frame(frame0_rgb)
        if mode == "sam2_auto_largest":
            return largest_mask(cand) if cand else None
        if mode == "sam2_auto_foreground":
            return _select_foreground_mask(cand, hw=hw) if cand else None
        if mode == "sam2_auto_best_iou":
            if not cand:
                return gt0
            best_iou = -1.0
            best = None
            for m in cand:
                inter = int(np.logical_and(m, gt0).sum())
                union = int(np.logical_or(m, gt0).sum())
                iou = 1.0 if union == 0 else (float(inter) / float(union))
                if iou > best_iou:
                    best_iou = iou
                    best = m
            return best.astype(bool) if best is not None else gt0
        raise ValueError(f"Unknown init mode: {mode}")

    for seq in seqs:
        frames_dir = davis_root / "JPEGImages" / "480p" / seq
        ann_dir = davis_root / "Annotations" / "480p" / seq
        if not frames_dir.is_dir() or not ann_dir.is_dir():
            CONSOLE.print(f"[yellow]Skip missing seq:[/] {seq}")
            continue

        frames_rgb, frame_names = load_frames_rgb(frames_dir, max_frames=args.max_frames)
        gt_masks = load_masks_bool(ann_dir, frame_names, max_frames=args.max_frames)
        hw = (int(frames_rgb.shape[1]), int(frames_rgb.shape[2]))
        baseline_mode = str(args.baseline_init) if args.baseline_init is not None else str(args.init)
        init_mask0_baseline = _choose_init_mask(
            baseline_mode,
            frame0_rgb=frames_rgb[0],
            gt0=gt_masks[0],
            hw=hw,
        )
        init_mask0_joint = _choose_init_mask(
            str(args.init),
            frame0_rgb=frames_rgb[0],
            gt0=gt_masks[0],
            hw=hw,
        )

        video = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).contiguous().float().unsqueeze(0)
        video = video.to(device, non_blocking=True)

        out_base = engine.run(
            video=video,
            frames_rgb_uint8=frames_rgb,
            sam2_video_path=str(frames_dir),
            init_mask0=init_mask0_baseline,
        )
        out_joint = engine.run(
            video=video,
            frames_rgb_uint8=frames_rgb,
            sam2_video_path=str(frames_dir),
            init_mask0=init_mask0_joint,
        )

        miou_base = mean_iou_video(out_base.masks_baseline, gt_masks)
        miou_joint = mean_iou_video(out_joint.masks_joint, gt_masks)
        delta = float(miou_joint - miou_base)
        f_base = mean_boundary_f_video(out_base.masks_baseline, gt_masks, bound_th=bound_th)
        f_joint = mean_boundary_f_video(out_joint.masks_joint, gt_masks, bound_th=bound_th)
        f_delta = float(f_joint - f_base)
        jf_base = float(0.5 * (miou_base + f_base))
        jf_joint = float(0.5 * (miou_joint + f_joint))
        jf_delta = float(jf_joint - jf_base)
        # Note: point supports are computed for the *joint run's* query set.
        support_sam2 = mean_support(out_joint.support_stats, "support_sam2_raw")
        support_joint = mean_support(out_joint.support_stats, "support_joint")
        support_delta = float(support_joint - support_sam2)

        results.append(
            {
                "seq": seq,
                "frames": int(frames_rgb.shape[0]),
                "baseline_init": str(baseline_mode),
                "joint_init": str(args.init),
                "miou_sam2": float(miou_base),
                "miou_joint": float(miou_joint),
                "delta": float(delta),
                "f_sam2": float(f_base),
                "f_joint": float(f_joint),
                "f_delta": float(f_delta),
                "jf_sam2": float(jf_base),
                "jf_joint": float(jf_joint),
                "jf_delta": float(jf_delta),
                "support_sam2": float(support_sam2),
                "support_joint": float(support_joint),
                "support_delta": float(support_delta),
                "refines": int(len(out_joint.refine_events)),
            }
        )

        CONSOLE.print(
            f"{seq:>16s}  "
            f"J={miou_base:.3f}->{miou_joint:.3f} ({delta:+.3f})  "
            f"F={f_base:.3f}->{f_joint:.3f} ({f_delta:+.3f})  "
            f"J&F={jf_base:.3f}->{jf_joint:.3f} ({jf_delta:+.3f})  "
            f"support={support_sam2:.3f}->{support_joint:.3f} ({support_delta:+.3f})"
        )

    elapsed = time.time() - t_start
    CONSOLE.print(f"[green]Done.[/] sequences={len(results)}  time={elapsed:.1f}s")

    if args.rank_by == "support":
        results_sorted = sorted(results, key=lambda r: (r["support_delta"], -r["support_sam2"]), reverse=True)
    elif args.rank_by == "jf":
        results_sorted = sorted(results, key=lambda r: (r.get("jf_delta", 0.0), -r.get("jf_sam2", 0.0)), reverse=True)
    else:
        results_sorted = sorted(results, key=lambda r: (r["delta"], -r["miou_sam2"]), reverse=True)
    poor_thr = float(args.poor_thr)
    if args.rank_by == "support":
        candidates = [r for r in results_sorted if float(r.get("support_sam2", 0.0)) < poor_thr]
    elif args.rank_by == "jf":
        candidates = [r for r in results_sorted if float(r.get("jf_sam2", 0.0)) < poor_thr]
    else:
        candidates = [r for r in results_sorted if float(r["miou_sam2"]) < poor_thr]
    topk = candidates[: int(args.topk)] if int(args.topk) > 0 else []

    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    for r in topk:
        seq = r["seq"]
        frames_dir = davis_root / "JPEGImages" / "480p" / seq
        ann_dir = davis_root / "Annotations" / "480p" / seq
        frames_rgb, frame_names = load_frames_rgb(frames_dir, max_frames=args.max_frames)
        gt_masks = load_masks_bool(ann_dir, frame_names, max_frames=args.max_frames)
        hw = (int(frames_rgb.shape[1]), int(frames_rgb.shape[2]))
        baseline_mode = str(r.get("baseline_init", args.baseline_init or args.init))
        joint_mode = str(r.get("joint_init", args.init))
        init_mask0_baseline = _choose_init_mask(
            baseline_mode,
            frame0_rgb=frames_rgb[0],
            gt0=gt_masks[0],
            hw=hw,
        )
        init_mask0_joint = _choose_init_mask(
            joint_mode,
            frame0_rgb=frames_rgb[0],
            gt0=gt_masks[0],
            hw=hw,
        )

        video = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).contiguous().float().unsqueeze(0)
        video = video.to(device, non_blocking=True)
        out_base = engine.run(
            video=video,
            frames_rgb_uint8=frames_rgb,
            sam2_video_path=str(frames_dir),
            init_mask0=init_mask0_baseline,
        )
        out_joint = engine.run(
            video=video,
            frames_rgb_uint8=frames_rgb,
            sam2_video_path=str(frames_dir),
            init_mask0=init_mask0_joint,
        )

        seq_dir = vis_dir / seq
        seq_dir.mkdir(parents=True, exist_ok=True)
        gt_mp4 = seq_dir / "gt.mp4"
        sam2_mp4 = seq_dir / "sam2.mp4"
        joint_mp4 = seq_dir / "joint.mp4"
        overlay_video(frames_rgb, gt_masks, out_mp4=gt_mp4, fps=int(args.fps), color_rgb=(255, 255, 255))
        overlay_video_with_points(
            frames_rgb,
            out_base.masks_baseline,
            out_base.tracks_xy,
            out_base.vis_scores,
            vis_thr=float(args.vis_score_thr),
            num_pos_points=int(out_base.num_pos_points),
            num_neg_points=int(out_base.num_neg_points),
            out_mp4=sam2_mp4,
            fps=int(args.fps),
            mask_color_rgb=(255, 0, 0),
        )
        overlay_video_with_points(
            frames_rgb,
            out_joint.masks_joint,
            out_joint.tracks_xy,
            out_joint.vis_scores,
            vis_thr=float(args.vis_score_thr),
            num_pos_points=int(out_joint.num_pos_points),
            num_neg_points=int(out_joint.num_neg_points),
            out_mp4=joint_mp4,
            fps=int(args.fps),
            mask_color_rgb=(0, 255, 0),
        )

        compose_mosaic_mp4(
            [
                MosaicInput(label="GT", video_path=gt_mp4),
                MosaicInput(
                    label=f"SAM2 J&F={r.get('jf_sam2', 0.0):.3f} J={r['miou_sam2']:.3f} sup={r.get('support_sam2', 0.0):.3f}",
                    video_path=sam2_mp4,
                ),
                MosaicInput(
                    label=f"Joint J&F={r.get('jf_joint', 0.0):.3f} J={r['miou_joint']:.3f} sup={r.get('support_joint', 0.0):.3f}",
                    video_path=joint_mp4,
                ),
            ],
            out_mp4=seq_dir / "mosaic.mp4",
            cols=3,
            fps=float(args.fps),
        )

    def _mean_result(key: str) -> float:
        vals = [float(r.get(key, 0.0)) for r in results]
        if not vals:
            return 0.0
        return float(np.mean(np.asarray(vals, dtype=np.float32)))

    summary = {
        "sequences": int(len(results)),
        "bound_th": float(bound_th),
        "mean_j_sam2": _mean_result("miou_sam2"),
        "mean_j_joint": _mean_result("miou_joint"),
        "mean_f_sam2": _mean_result("f_sam2"),
        "mean_f_joint": _mean_result("f_joint"),
        "mean_jf_sam2": _mean_result("jf_sam2"),
        "mean_jf_joint": _mean_result("jf_joint"),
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
