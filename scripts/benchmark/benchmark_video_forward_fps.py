#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from retracker.inference.engines.offline import ReTrackerEngine


def _build_queries(num_points: int, frame_idx: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    n_side = int(num_points**0.5)
    n_side = max(1, n_side)
    ys = torch.linspace(0, h - 1, steps=n_side, device=device)
    xs = torch.linspace(0, w - 1, steps=n_side, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    pts = pts[:num_points]
    if pts.shape[0] < num_points:
        pad = pts[:1].repeat(num_points - pts.shape[0], 1)
        pts = torch.cat([pts, pad], dim=0)

    t = torch.full((num_points, 1), float(frame_idx), device=device)
    q = torch.cat([t, pts], dim=-1).unsqueeze(0)
    return q


def _make_dummy_video(frames: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    video = torch.randint(0, 255, (1, frames, 3, h, w), dtype=torch.uint8, device=device)
    return video


def _run_once(
    engine: ReTrackerEngine,
    video: torch.Tensor,
    queries: torch.Tensor,
    *,
    use_joint: bool,
    window: int,
    sliding: bool,
    overlap: float,
    multi_frame_decoder: bool,
    warmup: int,
    repeat: int,
) -> dict[str, float]:
    model = engine.model
    model.use_joint_video_forward = bool(use_joint)
    model.joint_video_forward_frames = int(window)
    model.joint_video_forward_sliding = bool(sliding)
    model.joint_video_forward_overlap = overlap
    model.multi_frame_decoder = bool(multi_frame_decoder)

    for _ in range(warmup):
        _ = engine.video_forward(video, queries)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        _ = engine.video_forward(video, queries)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    avg_sec = (t1 - t0) / repeat
    fps = float(video.shape[1]) / avg_sec
    return {
        "avg_sec": avg_sec,
        "fps": fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ReTracker video_forward FPS")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to .ckpt")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--query-frame", type=int, default=0)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--include-multiframe-decoder",
        action="store_true",
        help="Also benchmark joint modes with multi_frame_decoder=True",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = ReTrackerEngine(ckpt_path=str(ckpt_path), interp_shape=(args.height, args.width))
    engine.model.to(device)
    engine.model.eval()

    video = _make_dummy_video(args.frames, args.height, args.width, device=torch.device("cpu"))
    queries = _build_queries(
        num_points=args.points,
        frame_idx=args.query_frame,
        h=args.height,
        w=args.width,
        device=device,
    )

    modes = [
        ("legacy_pairwise", False, args.window, False, args.overlap, False),
        ("joint_single_chunk", True, max(args.frames, 2), False, args.overlap, False),
        ("joint_overlap_0", True, args.window, True, 0.0, False),
        ("joint_overlap_50", True, args.window, True, args.overlap, False),
    ]
    if args.include_multiframe_decoder:
        modes.extend(
            [
                ("joint_chunk_mfdec", True, max(args.frames, 2), False, args.overlap, True),
                ("joint_overlap0_mfdec", True, args.window, True, 0.0, True),
                ("joint_overlap50_mfdec", True, args.window, True, args.overlap, True),
            ]
        )

    print(f"Device: {device}")
    print(
        f"Input: frames={args.frames}, size={args.height}x{args.width}, points={args.points}, "
        f"window={args.window}, overlap={args.overlap}"
    )

    for name, use_joint, window, sliding, overlap, multi_frame_decoder in modes:
        result = _run_once(
            engine,
            video,
            queries,
            use_joint=use_joint,
            window=window,
            sliding=sliding,
            overlap=overlap,
            multi_frame_decoder=multi_frame_decoder,
            warmup=args.warmup,
            repeat=args.repeat,
        )
        print(
            f"{name:>18}: {result['fps']:.2f} FPS "
            f"(avg {result['avg_sec']:.4f}s/video)"
        )


if __name__ == "__main__":
    main()
