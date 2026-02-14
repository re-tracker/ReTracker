"""SAMv2(SAM2) + ReTracker joint inference pipeline (IO + visualization)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from retracker.apps.config.samv2_joint_config import Samv2JointConfig
from retracker.apps.runtime.samv2_joint_engine import Samv2JointEngine, Samv2JointOutputs
from retracker.apps.utils import detect_video_rotation
from retracker.utils.rich_utils import CONSOLE


def _require_cv2():
    try:
        import cv2  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModuleNotFoundError("OpenCV (cv2) is required for samv2_joint app.") from exc
    return cv2


def _require_imageio():
    try:
        import imageio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModuleNotFoundError("imageio is required for samv2_joint app.") from exc
    return imageio


def _overlay_mask(frame_rgb: np.ndarray, mask_bool: np.ndarray, *, color_rgb=(0, 255, 0), alpha=0.5) -> np.ndarray:
    frame = np.asarray(frame_rgb).copy()
    mask = np.asarray(mask_bool).astype(bool, copy=False)
    if not mask.any():
        return frame
    overlay = np.zeros_like(frame)
    overlay[mask] = np.asarray(color_rgb, dtype=np.uint8)
    out = frame.astype(np.float32) * (1.0 - float(alpha)) + overlay.astype(np.float32) * float(alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_points(frame_rgb: np.ndarray, points_xy: np.ndarray, *, color_rgb=(255, 0, 0), radius=2) -> np.ndarray:
    cv2 = _require_cv2()
    out = np.asarray(frame_rgb).copy()
    pts = np.asarray(points_xy, dtype=np.float32)
    for x, y in pts.tolist():
        # cv2 draw ops write raw channel values; our frames are RGB already.
        cv2.circle(out, (int(round(x)), int(round(y))), int(radius), color_rgb, thickness=-1)
    return out


def _draw_contour(frame_rgb: np.ndarray, mask_bool: np.ndarray, *, color_rgb=(255, 255, 0), thickness=2) -> np.ndarray:
    cv2 = _require_cv2()
    out = np.asarray(frame_rgb).copy()
    m = (np.asarray(mask_bool).astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out, contours, -1, color_rgb, thickness=int(thickness))
    return out


class Samv2JointPipeline:
    def __init__(self, cfg: Samv2JointConfig):
        self.cfg = cfg
        self.engine = Samv2JointEngine(cfg)

        self.output_root = Path(cfg.output.output_dir)
        self.output_root.mkdir(parents=True, exist_ok=True)

    def _extract_frames_to_jpeg_dir(
        self,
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
        # If the directory already exists, avoid mixing runs.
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

    def _render_overlay_video(
        self,
        *,
        frames_rgb_uint8: np.ndarray,
        masks_bool: np.ndarray,
        tracks_xy: np.ndarray,
        vis_scores: np.ndarray,
        vis_thr: float,
        num_pos_points: int,
        num_neg_points: int,
        out_path: Path,
        fps: int,
    ) -> None:
        imageio = _require_imageio()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(out_path), fps=int(fps))
        try:
            for t in range(int(frames_rgb_uint8.shape[0])):
                frame = frames_rgb_uint8[t]
                mask = masks_bool[t]
                pos = tracks_xy[t, : int(num_pos_points)]
                pos_vis = vis_scores[t, : int(num_pos_points)] >= float(vis_thr)
                pts_pos = pos[pos_vis]
                vis = _overlay_mask(frame, mask, color_rgb=(0, 255, 0), alpha=0.45)
                vis = _draw_contour(vis, mask, color_rgb=(255, 255, 0), thickness=2)
                vis = _draw_points(vis, pts_pos, color_rgb=(255, 0, 0), radius=2)
                if int(num_neg_points) > 0:
                    neg = tracks_xy[t, int(num_pos_points) : int(num_pos_points) + int(num_neg_points)]
                    neg_vis = vis_scores[t, int(num_pos_points) : int(num_pos_points) + int(num_neg_points)] >= float(
                        vis_thr
                    )
                    pts_neg = neg[neg_vis]
                    vis = _draw_points(vis, pts_neg, color_rgb=(0, 128, 255), radius=2)
                writer.append_data(vis)
        finally:
            writer.close()

    def run(self, *, video_path: str) -> Samv2JointOutputs:
        cfg = self.cfg

        video_name = Path(video_path).stem
        run_dir = (self.output_root / video_name).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        frames_dir = run_dir / "sam2_frames"
        frames_rgb_uint8 = self._extract_frames_to_jpeg_dir(
            video_path=video_path,
            out_dir=frames_dir,
            resized_wh=cfg.video.resized_wh,
            max_frames=cfg.video.max_frames,
            auto_rotate=cfg.video.auto_rotate,
        )

        # Build torch video for ReTracker.
        video = torch.from_numpy(frames_rgb_uint8).permute(0, 3, 1, 2).contiguous().float()  # (T,3,H,W)
        video = video.unsqueeze(0).to(self.engine.tracker.config.device, non_blocking=True)  # (1,T,3,H,W)

        outputs = self.engine.run(video=video, frames_rgb_uint8=frames_rgb_uint8, sam2_video_path=str(frames_dir))

        # Save metrics.
        metrics = {
            "config": asdict(cfg),
            "support_stats": outputs.support_stats,
            "refine_events": outputs.refine_events,
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        if cfg.output.save_npz:
            np.savez_compressed(
                run_dir / "tracks.npz",
                queries_txy=outputs.queries_txy,
                tracks_xy=outputs.tracks_xy,
                vis_scores=outputs.vis_scores,
            )

        if cfg.output.save_video:
            self._render_overlay_video(
                frames_rgb_uint8=frames_rgb_uint8,
                masks_bool=outputs.masks_baseline,
                tracks_xy=outputs.tracks_xy,
                vis_scores=outputs.vis_scores,
                vis_thr=float(cfg.fusion.vis_score_thr),
                num_pos_points=int(outputs.num_pos_points),
                num_neg_points=int(outputs.num_neg_points),
                out_path=run_dir / "baseline_overlay.mp4",
                fps=int(cfg.visualization.fps),
            )
            self._render_overlay_video(
                frames_rgb_uint8=frames_rgb_uint8,
                masks_bool=outputs.masks_joint,
                tracks_xy=outputs.tracks_xy,
                vis_scores=outputs.vis_scores,
                vis_thr=float(cfg.fusion.vis_score_thr),
                num_pos_points=int(outputs.num_pos_points),
                num_neg_points=int(outputs.num_neg_points),
                out_path=run_dir / "joint_overlay.mp4",
                fps=int(cfg.visualization.fps),
            )

        CONSOLE.print(f"[green]Done.[/green] Outputs in: {run_dir}", markup=True)
        return outputs
