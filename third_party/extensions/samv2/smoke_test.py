#!/usr/bin/env python3
"""SAMv2 (SAM2) smoke test.

This script validates that SAM2 is correctly installed inside
`samv2_retracker_env` by running:
  1) automatic mask generation on frame 0
  2) video propagation from the selected mask

It writes a simple overlay video to `outputs/samv2_smoke/`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from retracker.apps.components.sam2 import Sam2VideoSegmenter, Sam2VideoSegmenterConfig
from retracker.apps.utils import detect_video_rotation
from retracker.utils.rich_utils import CONSOLE


def _require_cv2():
    try:
        import cv2  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModuleNotFoundError("OpenCV (cv2) is required for SAM2 smoke test.") from exc
    return cv2


def _require_imageio():
    try:
        import imageio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModuleNotFoundError("imageio is required for SAM2 smoke test.") from exc
    return imageio


def _extract_frames_to_jpeg_dir(
    *,
    video_path: str,
    out_dir: Path,
    resized_wh: Tuple[int, int],
    max_frames: Optional[int],
    auto_rotate: bool,
) -> np.ndarray:
    """Decode a video and write 00000.jpg... into out_dir. Returns RGB frames."""
    cv2 = _require_cv2()

    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.jpg"):
        p.unlink()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    _, needs_180_rotation = detect_video_rotation(video_path) if auto_rotate else (0, False)

    w, h = int(resized_wh[0]), int(resized_wh[1])
    frames_rgb: list[np.ndarray] = []
    idx = 0
    while True:
        if max_frames is not None and idx >= int(max_frames):
            break
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if needs_180_rotation:
            frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)
        frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out_dir / f"{idx:05d}.jpg"), frame_bgr)
        frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        idx += 1

    cap.release()
    if not frames_rgb:
        raise RuntimeError(f"No frames extracted from video: {video_path}")
    return np.stack(frames_rgb, axis=0).astype(np.uint8)


def _largest_mask(masks: list[np.ndarray]) -> np.ndarray:
    if not masks:
        raise RuntimeError("SAM2 automatic mask generator returned 0 masks.")
    areas = np.array([int(np.asarray(m).astype(bool).sum()) for m in masks], dtype=np.int64)
    return np.asarray(masks[int(np.argmax(areas))]).astype(bool)


def _overlay_mask(frame_rgb: np.ndarray, mask_bool: np.ndarray, *, color_rgb=(0, 255, 0), alpha=0.45) -> np.ndarray:
    frame = np.asarray(frame_rgb).copy()
    mask = np.asarray(mask_bool).astype(bool, copy=False)
    if not mask.any():
        return frame
    overlay = np.zeros_like(frame)
    overlay[mask] = np.asarray(color_rgb, dtype=np.uint8)
    out = frame.astype(np.float32) * (1.0 - float(alpha)) + overlay.astype(np.float32) * float(alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAM2 smoke test (auto mask + video propagation)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default="retracker/apps/assets/horsejump-high.mp4",
        help="Input mp4 video path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/samv2_smoke",
        help="Output directory",
    )
    parser.add_argument(
        "--model_cfg",
        type=str,
        default="configs/sam2.1/sam2.1_hiera_s.yaml",
        help="SAM2 hydra config",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="weights/sam2/sam2.1_hiera_small.pt",
        help="SAM2 checkpoint path",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu/cuda:0)")
    parser.add_argument("--resized_wh", type=int, nargs=2, default=(512, 384), metavar=("W", "H"))
    parser.add_argument("--max_frames", type=int, default=120, help="Limit frames for a quick smoke test")
    parser.add_argument("--fps", type=int, default=10, help="Overlay output FPS")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    frames_dir = out_root / "frames"
    frames_rgb = _extract_frames_to_jpeg_dir(
        video_path=args.video_path,
        out_dir=frames_dir,
        resized_wh=tuple(args.resized_wh),
        max_frames=int(args.max_frames) if args.max_frames is not None else None,
        auto_rotate=True,
    )

    seg = Sam2VideoSegmenter(
        Sam2VideoSegmenterConfig(
            ckpt_path=args.ckpt_path,
            model_cfg=args.model_cfg,
            device=args.device,
        )
    )

    CONSOLE.print("[bold green]Running SAM2 auto segmentation on frame 0...[/bold green]")
    masks0 = seg.auto_segment_first_frame(frames_rgb[0])
    init_mask = _largest_mask(masks0)
    CONSOLE.print(f"  candidate masks: {len(masks0)}  init_area: {int(init_mask.sum())}")

    CONSOLE.print("[bold green]Propagating in video...[/bold green]")
    t0 = time.time()
    masks = seg.propagate(video_path=str(frames_dir), init_mask=init_mask, init_frame_idx=0)
    dt = time.time() - t0
    fps = float(masks.shape[0]) / max(1e-6, dt)
    CONSOLE.print(f"  frames: {masks.shape[0]}  time: {dt:.2f}s  fps: {fps:.2f}")
    CONSOLE.print("  refine_events: 0")

    imageio = _require_imageio()
    overlay_path = out_root / "overlay.mp4"
    writer = imageio.get_writer(str(overlay_path), fps=int(args.fps))
    try:
        for i in range(int(frames_rgb.shape[0])):
            writer.append_data(_overlay_mask(frames_rgb[i], masks[i]))
    finally:
        writer.close()

    CONSOLE.print(f"[green]Wrote:[/] {overlay_path}")


if __name__ == "__main__":  # pragma: no cover
    main()

