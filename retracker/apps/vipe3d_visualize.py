#!/usr/bin/env python3
"""Visualize VIPE3D outputs (2D overlay + 3D world trajectories).

This reads the compressed NPZ produced by `retracker apps vipe3d` and exports:
- a 2D overlay MP4 (points drawn on VIPE RGB)
- a 3D MP4 (virtual camera view of world points)
- an optional side-by-side mosaic MP4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import colorsys

import numpy as np

from retracker.utils.rich_utils import CONSOLE, enable_file_logging


def _as_path(x: np.ndarray | str) -> Path:
    return Path(str(x))


def _npz_get(d: np.lib.npyio.NpzFile, key: str, default: object | None = None) -> object | None:
    return d[key] if key in d else default


def _color_rgb(track_id: int) -> tuple[int, int, int]:
    # Deterministic, high-contrast-ish colors using golden-ratio hue steps.
    hue = (track_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(255 * r), int(255 * g), int(255 * b)


def _look_at_w2c(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build a world-to-camera rotation with OpenCV-ish axes (x right, y down, z forward)."""
    cam_pos = np.asarray(cam_pos, dtype=np.float32).reshape(3)
    target = np.asarray(target, dtype=np.float32).reshape(3)
    up = np.asarray(up, dtype=np.float32).reshape(3)

    forward = target - cam_pos
    f_norm = float(np.linalg.norm(forward))
    if f_norm < 1e-6:
        forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        forward = forward / f_norm

    right = np.cross(forward, up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-6:
        # Pick an arbitrary fallback up.
        up2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, up2)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / r_norm
    else:
        right = right / r_norm

    up_cam = np.cross(right, forward)
    u_norm = float(np.linalg.norm(up_cam))
    if u_norm < 1e-6:
        up_cam = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        up_cam = up_cam / u_norm

    down = -up_cam
    # Rows are camera axes in world coordinates.
    return np.stack([right, down, forward], axis=0).astype(np.float32)


def _project_points(
    points_world: np.ndarray,
    *,
    cam_pos: np.ndarray,
    r_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_depth: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points to pixels. Returns (xy, valid_mask)."""
    pts_cam = (points_world - cam_pos[None, :]) @ r_w2c.T
    z = pts_cam[:, 2].astype(np.float32)
    valid = np.isfinite(z) & (z > np.float32(min_depth))
    xy = np.full((len(points_world), 2), np.nan, dtype=np.float32)
    if not bool(valid.any()):
        return xy, valid

    x = pts_cam[valid, 0].astype(np.float32) / z[valid]
    y = pts_cam[valid, 1].astype(np.float32) / z[valid]
    xy[valid, 0] = x * np.float32(fx) + np.float32(cx)
    xy[valid, 1] = y * np.float32(fy) + np.float32(cy)
    return xy, valid


def _load_video_frames_rgb(video_path: Path, *, max_frames: int | None = None) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    frames: list[np.ndarray] = []
    while True:
        if max_frames is not None and len(frames) >= int(max_frames):
            break
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    return frames


def _write_mp4_rgb(frames_rgb: list[np.ndarray], out_path: Path, *, fps: int) -> None:
    import imageio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(out_path), fps=int(fps)) as w:
        for fr in frames_rgb:
            w.append_data(fr)
    CONSOLE.print(f"[green]Saved:[/] {out_path}")


def _draw_tracks_2d_overlay(
    frames_rgb: list[np.ndarray],
    *,
    tracks_xy: np.ndarray,  # (T,N,2)
    valid_mask: np.ndarray,  # (T,N)
    trace_len: int,
    point_radius: int,
) -> list[np.ndarray]:
    import cv2

    t, n, _ = tracks_xy.shape
    out_frames: list[np.ndarray] = []
    for ti in range(min(t, len(frames_rgb))):
        fr_bgr = cv2.cvtColor(frames_rgb[ti], cv2.COLOR_RGB2BGR)

        for i in range(n):
            if not bool(valid_mask[ti, i]):
                continue
            color_rgb = _color_rgb(i)
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

            # Trace (past -> current).
            if trace_len > 1:
                start = max(0, ti - trace_len + 1)
                pts = tracks_xy[start : ti + 1, i]
                ok = valid_mask[start : ti + 1, i]
                pts = pts[ok]
                if len(pts) >= 2:
                    poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(fr_bgr, [poly], False, color_bgr, thickness=2)

            x, y = tracks_xy[ti, i]
            cv2.circle(fr_bgr, (int(round(x)), int(round(y))), int(point_radius), color_bgr, -1)

        out_frames.append(cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB))

    return out_frames


def _render_tracks_3d_video(
    *,
    xyz_world: np.ndarray,  # (T,N,3)
    valid_mask: np.ndarray,  # (T,N)
    poses_c2w: np.ndarray,  # (T,4,4)
    intrinsics_fx_fy_cx_cy: np.ndarray,  # (T,4)
    ids: list[int],
    out_wh: tuple[int, int],
    fps: int,
    trace_len: int,
    point_radius: int,
    camera_mode: str,
    camera_distance_scale: float,
    orbit_cycles: float,
) -> list[np.ndarray]:
    import cv2

    t, n, _ = xyz_world.shape
    w, h = out_wh

    pts_all = xyz_world[valid_mask]
    if pts_all.size == 0:
        raise ValueError("No valid 3D points to visualize.")

    scene_center = np.median(pts_all, axis=0).astype(np.float32)

    cam_centers = poses_c2w[:, :3, 3].astype(np.float32)
    centers0 = cam_centers - scene_center[None, :]
    if np.isfinite(centers0).all() and centers0.shape[0] >= 3:
        _, _, vh = np.linalg.svd(centers0, full_matrices=False)
        b1 = vh[0].astype(np.float32)
        b2 = vh[1].astype(np.float32) if vh.shape[0] > 1 else np.array([0, 1, 0], dtype=np.float32)
        b3 = vh[2].astype(np.float32) if vh.shape[0] > 2 else np.cross(b1, b2)
    else:
        b1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        b3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Make right-handed.
    if float(np.linalg.det(np.stack([b1, b2, b3], axis=1))) < 0.0:
        b3 = -b3

    cam_r = float(np.median(np.linalg.norm(centers0, axis=1)))
    if not np.isfinite(cam_r) or cam_r < 1e-3:
        cam_r = float(np.percentile(np.linalg.norm(pts_all - scene_center[None, :], axis=1), 90))
    cam_r = max(cam_r, 0.5) * float(camera_distance_scale)
    cam_h = cam_r * 0.25

    fx0, fy0, cx0, cy0 = [float(v) for v in intrinsics_fx_fy_cx_cy[0]]
    # Scale intrinsics if out_wh differs from the VIPE RGB.
    # (vipe3d always tracks on VIPE's saved RGB, so cx0,cy0 are in that pixel space.)
    rgb_w = int(round(cx0 * 2)) if cx0 > 0 else w
    rgb_h = int(round(cy0 * 2)) if cy0 > 0 else h
    sx = w / float(rgb_w) if rgb_w > 0 else 1.0
    sy = h / float(rgb_h) if rgb_h > 0 else 1.0
    fx = fx0 * sx
    fy = fy0 * sy
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    frames: list[np.ndarray] = []
    for ti in range(t):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)  # dark background

        if camera_mode == "orbit":
            angle = float(2.0 * np.pi * orbit_cycles * (ti / max(t - 1, 1)))
            cam_pos = (
                scene_center
                + cam_r * (np.cos(angle) * b1 + np.sin(angle) * b2)
                + cam_h * b3
            )
            r_w2c = _look_at_w2c(cam_pos, scene_center, up=b3)
        else:
            c2w = poses_c2w[ti].astype(np.float32)
            cam_pos = c2w[:3, 3]
            if camera_mode == "vipe_scaled":
                cam_pos = scene_center + (cam_pos - scene_center) * float(camera_distance_scale)
            r_w2c = np.linalg.inv(c2w)[:3, :3].astype(np.float32)

        # Draw traces first (thin), then current points on top.
        for track_id in ids:
            if not bool(valid_mask[ti, track_id]):
                continue
            color_rgb = _color_rgb(track_id)
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

            if trace_len > 1:
                start = max(0, ti - trace_len + 1)
                pts = xyz_world[start : ti + 1, track_id]
                ok = valid_mask[start : ti + 1, track_id]
                pts = pts[ok]
                if len(pts) >= 2:
                    xy, ok2 = _project_points(
                        pts,
                        cam_pos=cam_pos,
                        r_w2c=r_w2c,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                    )
                    poly = xy[ok2]
                    if len(poly) >= 2:
                        poly_i = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                        cv2.polylines(canvas, [poly_i], False, color_bgr, thickness=2)

        pts_now = xyz_world[ti, ids]
        ok_now = valid_mask[ti, ids]
        if bool(ok_now.any()):
            xy, ok_proj = _project_points(
                pts_now[ok_now],
                cam_pos=cam_pos,
                r_w2c=r_w2c,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
            )
            # project_points returns xy for subset; ok_proj is in subset coords
            xy_ok = xy[ok_proj]
            ids_ok = np.array([i for i, ok in zip(ids, ok_now) if ok], dtype=np.int64)[ok_proj]

            # Depth sort (far first) for nicer compositing.
            pts_cam = (pts_now[ok_now][ok_proj] - cam_pos[None, :]) @ r_w2c.T
            z = pts_cam[:, 2].astype(np.float32)
            order = np.argsort(z)[::-1]
            for j in order:
                x, y = xy_ok[j]
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                if x < 0 or x >= w or y < 0 or y >= h:
                    continue
                tid = int(ids_ok[j])
                color_rgb = _color_rgb(tid)
                color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
                z_j = float(z[j])
                size = max(2, int(round(point_radius * (1.0 / max(np.sqrt(z_j), 1e-3)))))
                cv2.circle(canvas, (int(round(x)), int(round(y))), size, color_bgr, -1)

        cv2.putText(
            canvas,
            f"Frame {ti:04d}/{t-1:04d}  points={len(ids)}  mode={camera_mode}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (240, 240, 240),
            2,
        )

        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    return frames


def _load_ids_from_keypoints_json(path: Path) -> list[int]:
    data = json.loads(path.read_text())
    kps = data.get("keypoints", [])
    return [int(k["id"]) for k in kps]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export VIPE3D visualizations from the saved NPZ output",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--npz", type=str, required=True, help="Path to *_retracker_vipe3d.npz")
    parser.add_argument(
        "--keypoints_json",
        type=str,
        default=None,
        help="Optional keypoints JSON (e.g. *_keypoints_world_top20_smooth.json) to select point IDs",
    )
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="Explicit point IDs (overrides JSON)")
    parser.add_argument("--output_dir", type=str, default="./outputs/vipe3d_vis", help="Output directory")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["2d", "3d", "mosaic", "all"],
        default="all",
        help="Which visualization(s) to export",
    )
    parser.add_argument("--use_smooth", action=argparse.BooleanOptionalAction, default=True, help="Use smoothed 3D")
    parser.add_argument("--fps", type=int, default=15, help="Output video FPS")
    parser.add_argument("--trace_len", type=int, default=20, help="Trace length in frames (0 disables)")
    parser.add_argument("--point_radius", type=int, default=4, help="Base point radius (pixels)")
    parser.add_argument(
        "--camera_mode",
        type=str,
        choices=["orbit", "vipe", "vipe_scaled"],
        default="orbit",
        help="Virtual camera mode for 3D rendering",
    )
    parser.add_argument(
        "--camera_distance_scale",
        type=float,
        default=1.5,
        help="Camera distance multiplier (orbit radius or VIPE camera position scale)",
    )
    parser.add_argument("--orbit_cycles", type=float, default=1.0, help="Orbit cycles over the whole clip")
    parser.add_argument("--max_frames", type=int, default=None, help="Limit frames (debug)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enable_file_logging()

    npz_path = Path(args.npz)
    d = np.load(npz_path)

    rgb_path = _as_path(_npz_get(d, "rgb_path", ""))
    if not rgb_path.exists():
        raise FileNotFoundError(f"Missing rgb video referenced in NPZ: {rgb_path}")

    sequence = str(_npz_get(d, "sequence", npz_path.stem))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks_xy = d["tracks_xy"].astype(np.float32)
    visibility = _npz_get(d, "visibility", None)
    if visibility is not None:
        visibility = np.asarray(visibility).astype(np.float32)

    if bool(args.use_smooth):
        xyz_world = d["xyz_world_smooth"].astype(np.float32)
        valid_mask = d["valid_3d_smooth"].astype(bool)
    else:
        xyz_world = d["xyz_world"].astype(np.float32)
        valid_mask = d["valid_3d"].astype(bool)

    poses_c2w = d["poses_c2w"].astype(np.float32)
    intrinsics = d["intrinsics_fx_fy_cx_cy"].astype(np.float32)

    if args.max_frames is not None:
        mf = int(args.max_frames)
        tracks_xy = tracks_xy[:mf]
        if visibility is not None:
            visibility = visibility[:mf]
        xyz_world = xyz_world[:mf]
        valid_mask = valid_mask[:mf]
        poses_c2w = poses_c2w[:mf]
        intrinsics = intrinsics[:mf]

    t, n, _ = tracks_xy.shape
    if xyz_world.shape[:2] != (t, n):
        raise ValueError(f"NPZ arrays mismatch: tracks {tracks_xy.shape} vs xyz {xyz_world.shape}")

    ids: list[int]
    if args.ids:
        ids = [int(i) for i in args.ids]
    elif args.keypoints_json:
        ids = _load_ids_from_keypoints_json(Path(args.keypoints_json))
    else:
        ids = list(range(n))

    ids = [i for i in ids if 0 <= i < n]
    if not ids:
        raise ValueError("No valid point IDs selected.")

    CONSOLE.print(f"[dim]Video:[/] {rgb_path}  T={t}  N={n}  selected={len(ids)}")

    frames_rgb = _load_video_frames_rgb(rgb_path, max_frames=t)

    trace_len = max(int(args.trace_len), 0)
    point_radius = max(int(args.point_radius), 1)

    mode = str(args.mode)
    want_2d = mode in {"2d", "mosaic", "all"}
    want_3d = mode in {"3d", "mosaic", "all"}
    want_mosaic = mode in {"mosaic", "all"}

    overlay_frames: list[np.ndarray] | None = None
    frames_3d: list[np.ndarray] | None = None

    if want_2d:
        # Prefer 3D-valid mask, but fall back to visibility if needed.
        if visibility is not None:
            vis_ok = visibility > 0.1
            mask2d = valid_mask & vis_ok
        else:
            mask2d = valid_mask

        overlay_frames = _draw_tracks_2d_overlay(
            frames_rgb,
            tracks_xy=tracks_xy[:, ids],
            valid_mask=mask2d[:, ids],
            trace_len=trace_len,
            point_radius=point_radius,
        )
        out_2d = out_dir / f"{sequence}_vis2d.mp4"
        _write_mp4_rgb(overlay_frames, out_2d, fps=int(args.fps))

    if want_3d:
        h, w = frames_rgb[0].shape[:2]
        frames_3d = _render_tracks_3d_video(
            xyz_world=xyz_world,
            valid_mask=valid_mask,
            poses_c2w=poses_c2w,
            intrinsics_fx_fy_cx_cy=intrinsics,
            ids=ids,
            out_wh=(w, h),
            fps=int(args.fps),
            trace_len=trace_len,
            point_radius=point_radius,
            camera_mode=str(args.camera_mode),
            camera_distance_scale=float(args.camera_distance_scale),
            orbit_cycles=float(args.orbit_cycles),
        )
        out_3d = out_dir / f"{sequence}_vis3d.mp4"
        _write_mp4_rgb(frames_3d, out_3d, fps=int(args.fps))

    if want_mosaic:
        if overlay_frames is None:
            overlay_frames = frames_rgb
        if frames_3d is None:
            h, w = frames_rgb[0].shape[:2]
            frames_3d = _render_tracks_3d_video(
                xyz_world=xyz_world,
                valid_mask=valid_mask,
                poses_c2w=poses_c2w,
                intrinsics_fx_fy_cx_cy=intrinsics,
                ids=ids,
                out_wh=(w, h),
                fps=int(args.fps),
                trace_len=trace_len,
                point_radius=point_radius,
                camera_mode=str(args.camera_mode),
                camera_distance_scale=float(args.camera_distance_scale),
                orbit_cycles=float(args.orbit_cycles),
            )

        mosaic = [np.concatenate([a, b], axis=1) for a, b in zip(overlay_frames, frames_3d)]
        out_m = out_dir / f"{sequence}_vis_mosaic.mp4"
        _write_mp4_rgb(mosaic, out_m, fps=int(args.fps))


if __name__ == "__main__":
    main()
