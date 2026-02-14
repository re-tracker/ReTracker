#!/usr/bin/env python3
"""VIPE + ReTracker: lift 2D point tracks to 3D using VIPE depth + camera poses.

Workflow (recommended):
1) Run VIPE on a raw video to produce `vipe_results/` (rgb/pose/intrinsics/depth).
2) Run this app on the VIPE artifacts to track 2D points with ReTracker and lift to 3D.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from retracker.utils.rich_utils import CONSOLE, enable_file_logging


def _infer_sequence_name(vipe_results: Path) -> str:
    rgb_dir = vipe_results / "rgb"
    mp4s = sorted(rgb_dir.glob("*.mp4"))
    if len(mp4s) == 1:
        return mp4s[0].stem
    raise ValueError(
        "Could not infer --sequence. Provide it explicitly, or ensure "
        f"{rgb_dir} contains exactly one mp4 (found {len(mp4s)})."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lift ReTracker 2D tracks into 3D using VIPE depth + camera poses",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--vipe_results", type=str, required=True, help="VIPE output directory (e.g., vipe_results/)")
    parser.add_argument("--sequence", type=str, default=None, help="Sequence/artifact name (mp4 stem under rgb/)")

    parser.add_argument("--ckpt_path", type=str, required=True, help="ReTracker checkpoint path")
    parser.add_argument("--output_dir", type=str, default="./outputs/vipe3d", help="Output directory")

    parser.add_argument("--query_path", type=str, default=None, help="Custom query points (NPZ/TXT) in (t,x,y) format")
    parser.add_argument("--grid_size", type=int, default=20, help="Grid size when --query_path is not provided")
    parser.add_argument("--initial_frame", type=int, default=0, help="Frame index for query initialization")
    parser.add_argument("--max_frames", type=int, default=None, help="Limit number of frames (for debugging)")

    parser.add_argument("--device", type=str, default="auto", help="Device for inference (auto/cpu/cuda:0/...)")
    parser.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="bf16", help="Inference dtype")
    parser.add_argument(
        "--fast_start",
        action="store_true",
        help="Skip DINOv3 hub weight loading (recommended for full ReTracker checkpoints)",
    )

    parser.add_argument("--benchmark", action="store_true", help="Run a VIPE self-consistency benchmark")
    parser.add_argument(
        "--depth_consistency_threshold",
        type=float,
        default=0.05,
        help="Depth consistency threshold (m) for benchmark visibility gating",
    )

    return parser.parse_args()


def _video_size(video_path: Path) -> tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Failed to get video size from: {video_path}")
    return w, h


def main() -> None:
    args = parse_args()
    enable_file_logging()

    # Lazy heavy imports (keeps `--help` fast).
    import torch

    from retracker.apps.config.base_config import ModelConfig, QueryConfig, VideoConfig
    from retracker.apps.runtime.query_generator import QueryGeneratorFactory
    from retracker.apps.runtime.tracker import Tracker
    from retracker.apps.runtime.video_loader import VideoLoaderFactory
    from retracker.apps.vipe3d.artifacts import (
        VipeArtifacts,
        VipeDepthZipSource,
        load_vipe_intrinsics_fx_fy_cx_cy,
        load_vipe_poses_c2w,
    )
    from retracker.apps.vipe3d.benchmark import compute_static_world_gt_tracks
    from retracker.apps.vipe3d.lift import lift_2d_tracks_to_world
    from retracker.apps.vipe3d.smoothing import smooth_xyz_world_tracks
    from retracker.utils.device import resolve_device

    vipe_results = Path(args.vipe_results)
    sequence = args.sequence or _infer_sequence_name(vipe_results)
    artifacts = VipeArtifacts(base_path=vipe_results, sequence=sequence)

    if not artifacts.rgb_path.exists():
        raise FileNotFoundError(f"Missing VIPE rgb artifact: {artifacts.rgb_path}")
    if not artifacts.pose_path.exists():
        raise FileNotFoundError(f"Missing VIPE pose artifact: {artifacts.pose_path}")
    if not artifacts.intrinsics_path.exists():
        raise FileNotFoundError(f"Missing VIPE intrinsics artifact: {artifacts.intrinsics_path}")
    if not artifacts.depth_path.exists():
        raise FileNotFoundError(f"Missing VIPE depth artifact: {artifacts.depth_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use VIPE's saved RGB to keep coordinate systems aligned (VIPE depth/intrinsics are for this video).
    video_path = artifacts.rgb_path
    w, h = _video_size(video_path)
    CONSOLE.print(f"[dim]VIPE RGB: {video_path} ({w}x{h})[/dim]")

    # ReTracker video decode must match the VIPE artifact resolution.
    video_cfg = VideoConfig(resized_wh=(w, h), max_frames=args.max_frames, backend="opencv", auto_rotate=False)
    model_cfg = ModelConfig(
        ckpt_path=args.ckpt_path,
        device=args.device,
        dtype=args.dtype,
        fast_start=args.fast_start,
    )
    query_cfg = QueryConfig(
        strategy="custom" if args.query_path else "grid",
        grid_size=args.grid_size,
        initial_frame=args.initial_frame,
    )

    device = resolve_device(model_cfg.device)
    video = VideoLoaderFactory.create(video_cfg).load(str(video_path), device=device)
    _, t, _, _, _ = video.shape
    CONSOLE.print(f"[dim]Loaded video tensor: T={t} device={device}[/dim]")

    query_gen = QueryGeneratorFactory.create(query_cfg)
    if args.query_path:
        queries = query_gen.generate(video, query_path=args.query_path)
    else:
        queries = query_gen.generate(video)

    tracker = Tracker(model_cfg)
    CONSOLE.print("[bold]Running ReTracker 2D tracking...[/bold]")
    trajectories, visibility = tracker.track(video, queries, use_aug=False)  # (B,T,N,2), (B,T,N)

    tracks_xy = trajectories[0].detach().cpu().numpy().astype(np.float32)  # (T,N,2)
    vis = visibility[0].detach().cpu().numpy().astype(np.float32)  # (T,N)

    CONSOLE.print("[bold]Loading VIPE pose/intrinsics/depth...[/bold]")
    poses_c2w = load_vipe_poses_c2w(artifacts.pose_path, num_frames=t)
    intrinsics = load_vipe_intrinsics_fx_fy_cx_cy(artifacts.intrinsics_path, num_frames=t)
    depth_source = VipeDepthZipSource(artifacts.depth_path)

    CONSOLE.print("[bold]Lifting to 3D (world frame)...[/bold]")
    xyz_world, valid_3d = lift_2d_tracks_to_world(
        tracks_xy=tracks_xy,
        depth_source=depth_source,
        intrinsics_fx_fy_cx_cy=intrinsics,
        poses_c2w=poses_c2w,
    )

    CONSOLE.print("[bold]Temporal smoothing (robust outlier rejection)...[/bold]")
    xyz_world_smooth, valid_3d_smooth, outliers_3d = smooth_xyz_world_tracks(
        xyz_world,
        valid_3d,
        window=11,
        n_sigmas=3.0,
        min_valid_in_window=3,
    )

    npz_path = out_dir / f"{sequence}_retracker_vipe3d.npz"
    np.savez_compressed(
        npz_path,
        tracks_xy=tracks_xy,
        visibility=vis,
        xyz_world=xyz_world,
        valid_3d=valid_3d,
        xyz_world_smooth=xyz_world_smooth,
        valid_3d_smooth=valid_3d_smooth,
        outliers_3d=outliers_3d,
        intrinsics_fx_fy_cx_cy=intrinsics,
        poses_c2w=poses_c2w,
        sequence=sequence,
        vipe_results=str(vipe_results),
        rgb_path=str(video_path),
    )
    CONSOLE.print(f"[green]Saved:[/] {npz_path}")

    # A small, human-readable summary of keypoint 3D positions (initial frame).
    init = int(args.initial_frame)
    keypoints = []
    for i in range(tracks_xy.shape[1]):
        if not bool(valid_3d[init, i]):
            continue
        x0, y0, z0 = [float(v) for v in xyz_world[init, i]]

        med = None
        if bool(valid_3d_smooth[:, i].any()):
            med_xyz = np.median(xyz_world_smooth[valid_3d_smooth[:, i], i], axis=0)
            med = [float(v) for v in med_xyz]

        keypoints.append(
            {
                "id": int(i),
                "xyz_world_initial": [x0, y0, z0],
                "xyz_world_median": med,
                "valid_frames": int(valid_3d[:, i].sum()),
                "valid_frames_smooth": int(valid_3d_smooth[:, i].sum()),
            }
        )

    json_path = out_dir / f"{sequence}_keypoints_world.json"
    json_path.write_text(json.dumps({"sequence": sequence, "initial_frame": init, "keypoints": keypoints}, indent=2))
    CONSOLE.print(f"[green]Saved:[/] {json_path}")

    if args.benchmark:
        CONSOLE.print("[bold]Benchmark: VIPE self-consistency (static world points)[/bold]")
        valid0 = valid_3d[init]
        if not bool(valid0.any()):
            CONSOLE.print("[yellow]No valid 3D points on the initial frame; skipping benchmark.[/yellow]")
            return

        pts0 = xyz_world[init, valid0]  # (M,3)
        pred_xy = tracks_xy[:, valid0]  # (T,M,2)
        pred_xyz = xyz_world[:, valid0]  # (T,M,3)
        pred_valid = valid_3d[:, valid0]  # (T,M)

        gt_xy, gt_vis = compute_static_world_gt_tracks(
            points_world=pts0,
            poses_c2w=poses_c2w,
            intrinsics_fx_fy_cx_cy=intrinsics,
            depth_source=depth_source,
            depth_consistency_threshold=float(args.depth_consistency_threshold),
        )

        err2d = np.linalg.norm(pred_xy - gt_xy, axis=-1)  # (T,M)
        mask2d = gt_vis & np.isfinite(err2d)
        err2d_vals = err2d[mask2d]

        err3d = np.linalg.norm(pred_xyz - pts0[None, :, :], axis=-1)
        mask3d = gt_vis & pred_valid & np.isfinite(err3d)
        err3d_vals = err3d[mask3d]

        def _stats(x: np.ndarray) -> dict[str, float]:
            if x.size == 0:
                return {"count": 0.0}
            return {
                "count": float(x.size),
                "mean": float(x.mean()),
                "median": float(np.median(x)),
                "p90": float(np.percentile(x, 90)),
            }

        metrics = {
            "err2d_px": _stats(err2d_vals),
            "err3d_m": _stats(err3d_vals),
            "gt_visible_ratio": float(gt_vis.mean()),
        }

        metrics_path = out_dir / f"{sequence}_benchmark_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))
        CONSOLE.print(json.dumps(metrics, indent=2))
        CONSOLE.print(f"[green]Saved:[/] {metrics_path}")

    # Best-effort: release GPU memory when called from notebooks/scripts.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
