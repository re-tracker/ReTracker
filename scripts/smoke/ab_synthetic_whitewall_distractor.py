#!/usr/bin/env python3
"""A/B sanity test for low-texture jitter / distractor snapping.

This script generates a synthetic clip:
- Background follows a known affine motion (camera motion).
- A rectangular "white wall" region is flattened to low texture.
- A high-texture foreground patch moves across the wall region (distractor).

We then track a mixture of:
- points on the white wall (the failure case), and
- textured anchor points elsewhere (to support group prior estimation).

It runs two inference passes on the same clip:
1) baseline (group_prior disabled)
2) group_prior enabled (fine-level by default)

It reports simple metrics on the wall points and optionally saves two MP4s for visual inspection.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return int(self.x1 - self.x0)

    @property
    def h(self) -> int:
        return int(self.y1 - self.y0)


def _build_base_image(h: int, w: int, seed: int) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=3.0, sigmaY=3.0)

    # Add some structured edges for DINO-like features.
    for _ in range(60):
        x1 = int(rng.integers(0, w))
        y1 = int(rng.integers(0, h))
        x2 = int(np.clip(x1 + rng.normal(0.0, w * 0.15), 0, w - 1))
        y2 = int(np.clip(y1 + rng.normal(0.0, h * 0.15), 0, h - 1))
        color = tuple(int(x) for x in rng.integers(0, 256, size=3))
        thickness = int(rng.integers(1, 3))
        cv2.line(img, (x1, y1), (x2, y2), color=color, thickness=thickness, lineType=cv2.LINE_AA)

    return img


def _make_fg_patch(size: int, seed: int) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    patch = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    # Sharpen a bit to make it more "peak-y".
    patch = cv2.GaussianBlur(patch, (0, 0), sigmaX=0.6, sigmaY=0.6)
    return patch


def _apply_affine_to_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    # m: [2,3], pts: [N,2]
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    x = np.concatenate([pts.astype(np.float32), ones], axis=1)  # [N,3]
    return x @ m.T  # [N,2]


def _generate_clip(
    *,
    base: np.ndarray,
    t: int,
    wall: Rect,
    fg_patch: np.ndarray,
    dx_bg: float,
    dy_bg: float,
    rot_deg_per_frame: float,
    dx_fg: float,
    dy_fg: float,
    wall_color: int,
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray], list[Rect]]:
    """Return video uint8 (T,H,W,3), per-frame affine matrices, and foreground rects."""
    import cv2

    h, w = base.shape[:2]
    center = (w * 0.5, h * 0.5)

    rng = np.random.default_rng(seed)
    fg_size = int(fg_patch.shape[0])
    # Start so it will cross the wall region.
    start_x = int(np.clip(wall.x0 - fg_size, 0, w - fg_size))
    start_y = int(np.clip((wall.y0 + wall.y1) // 2 - fg_size // 2, 0, h - fg_size))
    # Add small randomness so it doesn't look too artificial.
    start_x = int(np.clip(start_x + rng.integers(-10, 11), 0, w - fg_size))
    start_y = int(np.clip(start_y + rng.integers(-10, 11), 0, h - fg_size))

    frames: list[np.ndarray] = []
    mats: list[np.ndarray] = []
    fg_rects: list[Rect] = []

    for ti in range(t):
        angle = float(rot_deg_per_frame) * float(ti)
        m = cv2.getRotationMatrix2D(center=center, angle=angle, scale=1.0).astype(np.float32)
        m[0, 2] += float(dx_bg) * float(ti)
        m[1, 2] += float(dy_bg) * float(ti)

        frame = cv2.warpAffine(
            base,
            m,
            dsize=(w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101,
        )

        # Flatten the wall region to low texture (white wall).
        frame[wall.y0 : wall.y1, wall.x0 : wall.x1, :] = int(wall_color)

        # Foreground distractor (high texture) moves independently.
        x_fg = int(np.clip(round(start_x + dx_fg * ti), 0, w - fg_size))
        y_fg = int(np.clip(round(start_y + dy_fg * ti), 0, h - fg_size))
        frame[y_fg : y_fg + fg_size, x_fg : x_fg + fg_size, :] = fg_patch

        frames.append(frame)
        mats.append(m)
        fg_rects.append(Rect(x_fg, y_fg, x_fg + fg_size, y_fg + fg_size))

    video = np.stack(frames, axis=0)  # (T,H,W,3)
    return video, mats, fg_rects


def _sample_queries(
    *,
    wall: Rect,
    h: int,
    w: int,
    n_wall: int,
    n_anchor: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)

    # Wall points (the failure case): inside wall rect with a small margin.
    margin = 6.0
    xs = rng.uniform(wall.x0 + margin, wall.x1 - margin, size=(n_wall,))
    ys = rng.uniform(wall.y0 + margin, wall.y1 - margin, size=(n_wall,))
    wall_pts = np.stack([xs, ys], axis=1).astype(np.float32)

    # Anchor points: sample outside the wall region (to provide texture anchors).
    anchors: list[tuple[float, float]] = []
    while len(anchors) < n_anchor:
        x = float(rng.uniform(0.0, float(w - 1)))
        y = float(rng.uniform(0.0, float(h - 1)))
        if wall.x0 <= x <= wall.x1 and wall.y0 <= y <= wall.y1:
            continue
        anchors.append((x, y))
    anchor_pts = np.array(anchors, dtype=np.float32)

    pts = np.concatenate([wall_pts, anchor_pts], axis=0)  # (N,2)
    return pts, int(n_wall)


def _compute_gt(pts0: np.ndarray, mats: list[np.ndarray]) -> np.ndarray:
    gt = [_apply_affine_to_points(m, pts0) for m in mats]
    return np.stack(gt, axis=0).astype(np.float32)  # (T,N,2)


def _compute_occ_mask(gt: np.ndarray, fg_rects: list[Rect], n_wall: int) -> np.ndarray:
    # Only for wall points.
    t = gt.shape[0]
    occ = np.zeros((t, n_wall), dtype=bool)
    for ti, r in enumerate(fg_rects):
        x = gt[ti, :n_wall, 0]
        y = gt[ti, :n_wall, 1]
        occ[ti] = (x >= r.x0) & (x <= r.x1) & (y >= r.y0) & (y <= r.y1)
    return occ


def _traj_from_model_output(out: dict, b: int, t: int, n: int) -> np.ndarray:
    # out["mkpts1_f"]: [B*N, T, 2]
    mkpts = out["mkpts1_f"]
    traj = mkpts.reshape(b, n, t, 2).permute(0, 2, 1, 3).detach().float().cpu().numpy()
    return traj[0]  # (T,N,2)


def _metrics(traj: np.ndarray, gt: np.ndarray, occ: np.ndarray, n_wall: int) -> dict[str, float]:
    err = np.linalg.norm(traj - gt, axis=-1)  # (T,N)
    err_w = err[:, :n_wall]

    mean_epe = float(err_w.mean())

    if bool(occ.any()):
        mean_epe_occ = float(err_w[occ].mean())
        mean_epe_noocc = float(err_w[~occ].mean())
    else:
        mean_epe_occ = float("nan")
        mean_epe_noocc = mean_epe

    vel = np.linalg.norm(np.diff(traj[:, :n_wall, :], axis=0), axis=-1)  # (T-1,Nw)
    max_jump = float(vel.max()) if vel.size > 0 else 0.0
    mean_jump = float(vel.mean()) if vel.size > 0 else 0.0

    acc = np.linalg.norm(np.diff(traj[:, :n_wall, :], n=2, axis=0), axis=-1)  # (T-2,Nw)
    jitter = float(acc.mean()) if acc.size > 0 else 0.0

    return {
        "mean_epe_wall": mean_epe,
        "mean_epe_wall_occ": mean_epe_occ,
        "mean_epe_wall_noocc": mean_epe_noocc,
        "max_jump_wall": max_jump,
        "mean_jump_wall": mean_jump,
        "jitter_wall": jitter,
    }


def _print_metrics(name: str, m: dict[str, float]) -> None:
    def _fmt(x: float) -> str:
        if np.isnan(x):
            return "nan"
        return f"{x:.3f}"

    print(f"[{name}] mean_epe_wall={_fmt(m['mean_epe_wall'])}  "
          f"occ={_fmt(m['mean_epe_wall_occ'])}  noocc={_fmt(m['mean_epe_wall_noocc'])}  "
          f"max_jump={_fmt(m['max_jump_wall'])}  jitter={_fmt(m['jitter_wall'])}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./outputs/smoke/whitewall_ab")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no_video", action="store_true", help="Skip saving MP4s (metrics only).")
    parser.add_argument("--gp_bias_strength", type=float, default=None)
    parser.add_argument("--gp_bias_sigma", type=float, default=None)
    parser.add_argument("--gp_huber_delta", type=float, default=None)
    parser.add_argument("--gp_anchors_topk", type=int, default=None)
    parser.add_argument("--gp_apply_levels", type=int, nargs="*", default=[2])

    parser.add_argument("--h", type=int, default=256)
    parser.add_argument("--w", type=int, default=256)
    parser.add_argument("--t", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--n_wall", type=int, default=120)
    parser.add_argument("--n_anchor", type=int, default=120)

    parser.add_argument("--wall_color", type=int, default=245)
    parser.add_argument("--wall_rect", type=int, nargs=4, default=[70, 60, 190, 190])
    parser.add_argument("--fg_size", type=int, default=44)

    parser.add_argument("--dx_bg", type=float, default=1.6)
    parser.add_argument("--dy_bg", type=float, default=0.8)
    parser.add_argument("--rot_deg", type=float, default=0.15)

    parser.add_argument("--dx_fg", type=float, default=4.2)
    parser.add_argument("--dy_fg", type=float, default=0.2)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wall = Rect(*[int(x) for x in args.wall_rect])

    base = _build_base_image(args.h, args.w, seed=int(args.seed))
    fg_patch = _make_fg_patch(int(args.fg_size), seed=int(args.seed) + 123)
    video_u8, mats, fg_rects = _generate_clip(
        base=base,
        t=int(args.t),
        wall=wall,
        fg_patch=fg_patch,
        dx_bg=float(args.dx_bg),
        dy_bg=float(args.dy_bg),
        rot_deg_per_frame=float(args.rot_deg),
        dx_fg=float(args.dx_fg),
        dy_fg=float(args.dy_fg),
        wall_color=int(args.wall_color),
        seed=int(args.seed) + 999,
    )

    pts0, n_wall = _sample_queries(
        wall=wall,
        h=args.h,
        w=args.w,
        n_wall=int(args.n_wall),
        n_anchor=int(args.n_anchor),
        seed=int(args.seed) + 2026,
    )
    gt = _compute_gt(pts0, mats)
    occ = _compute_occ_mask(gt, fg_rects, n_wall=n_wall)

    import torch
    from retracker.inference.engine import ReTrackerEngine

    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    engine = ReTrackerEngine(
        ckpt_path=args.ckpt_path,
        interp_shape=(int(args.h), int(args.w)),
        fast_start=True,
        compile=False,
        warmup=False,
    )
    engine.model.eval()
    engine.model.to(device)
    engine.model.set_max_queries(None)

    # Prepare tensors.
    video = (
        torch.from_numpy(video_u8)
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        .contiguous()
        .float()
        .div(255.0)
        .to(device)
    )  # (1,T,3,H,W) in [0,1]
    queries = torch.from_numpy(pts0).unsqueeze(0).to(device)  # (1,N,2)

    b, t, n = 1, int(args.t), int(pts0.shape[0])

    # --------------------
    # A) Baseline
    # --------------------
    engine.model.matches_refinement.group_prior_enable = False
    with torch.no_grad():
        out_base = engine.model.video_forward({"images": video, "queries": queries}, mode="eval")
    traj_base = _traj_from_model_output(out_base, b=b, t=t, n=n)
    m_base = _metrics(traj_base, gt, occ, n_wall=n_wall)

    # --------------------
    # B) Group prior enabled (fine-level by default)
    # --------------------
    engine.model.matches_refinement.group_prior_enable = True
    engine.model.matches_refinement.group_prior_apply_levels = [int(x) for x in args.gp_apply_levels]
    if args.gp_bias_strength is not None:
        engine.model.matches_refinement.group_prior_bias_strength = float(args.gp_bias_strength)
    if args.gp_bias_sigma is not None:
        engine.model.matches_refinement.group_prior_bias_sigma = float(args.gp_bias_sigma)
    if args.gp_huber_delta is not None:
        engine.model.matches_refinement.group_prior_huber_delta = float(args.gp_huber_delta)
    if args.gp_anchors_topk is not None:
        engine.model.matches_refinement.group_prior_anchors_topk = int(args.gp_anchors_topk)
    with torch.no_grad():
        out_gp = engine.model.video_forward({"images": video, "queries": queries}, mode="eval")
    traj_gp = _traj_from_model_output(out_gp, b=b, t=t, n=n)
    m_gp = _metrics(traj_gp, gt, occ, n_wall=n_wall)

    _print_metrics("baseline", m_base)
    _print_metrics("group_prior", m_gp)

    if args.no_video:
        return

    # Save videos for visual inspection.
    from retracker.visualization.visualizer import Visualizer

    vis = Visualizer(save_dir=str(out_dir), fps=10, linewidth=2, tracks_leave_trace=1)

    # Visualizer expects uint8-ish range.
    video_vis = torch.from_numpy(video_u8).permute(0, 3, 1, 2).unsqueeze(0).contiguous()
    tracks_base = torch.from_numpy(traj_base).unsqueeze(0)  # (1,T,N,2)
    tracks_gp = torch.from_numpy(traj_gp).unsqueeze(0)

    vis.visualize(video=video_vis, tracks=tracks_base, filename="whitewall_baseline", save_video=True)
    vis.visualize(video=video_vis, tracks=tracks_gp, filename="whitewall_group_prior", save_video=True)


if __name__ == "__main__":
    main()
