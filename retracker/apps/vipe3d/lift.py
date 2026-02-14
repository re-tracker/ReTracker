from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class DepthSource(Protocol):
    def get_depth(self, frame_idx: int) -> np.ndarray:
        """Return a (H, W) metric depth map for the given frame index."""


@dataclass(frozen=True)
class InMemoryDepthSource:
    """Simple depth source backed by a list of numpy arrays (for tests / small clips)."""

    depth_maps: list[np.ndarray]

    def get_depth(self, frame_idx: int) -> np.ndarray:
        return self.depth_maps[frame_idx]


def _sample_depth_bilinear(depth: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample depth at floating-point (x, y) pixel coordinates.

    Args:
        depth: (H, W) float depth map.
        xy: (N, 2) array of (x, y) coordinates.

    Returns:
        depths: (N,) sampled depth values (may be nan).
    """
    if xy.size == 0:
        return np.empty((0,), dtype=np.float32)

    h, w = depth.shape[:2]

    x = xy[:, 0].astype(np.float32)
    y = xy[:, 1].astype(np.float32)

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y1, 0, h - 1)

    Ia = depth[y0, x0]
    Ib = depth[y0, x1]
    Ic = depth[y1, x0]
    Id = depth[y1, x1]

    wa = (x1.astype(np.float32) - x) * (y1.astype(np.float32) - y)
    wb = (x - x0.astype(np.float32)) * (y1.astype(np.float32) - y)
    wc = (x1.astype(np.float32) - x) * (y - y0.astype(np.float32))
    wd = (x - x0.astype(np.float32)) * (y - y0.astype(np.float32))

    # If we clamped to the image boundary, x0==x1 or y0==y1; weights still sum to 1.
    return (wa * Ia + wb * Ib + wc * Ic + wd * Id).astype(np.float32)


def unproject_pinhole(
    xy: np.ndarray,
    depth: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Unproject pinhole pixels to camera-frame 3D (OpenCV convention).

    Args:
        xy: (N, 2) float pixel coordinates (x, y).
        depth: (N,) float metric depth (same units as desired output).

    Returns:
        xyz_cam: (N, 3) float camera coordinates.
    """
    z = depth.astype(np.float32)
    x = (xy[:, 0].astype(np.float32) - np.float32(cx)) / np.float32(fx) * z
    y = (xy[:, 1].astype(np.float32) - np.float32(cy)) / np.float32(fy) * z
    return np.stack([x, y, z], axis=-1)


def project_pinhole(
    xyz: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Project camera-frame 3D points to pinhole pixels."""
    z = xyz[:, 2].astype(np.float32)
    x = xyz[:, 0].astype(np.float32) / z
    y = xyz[:, 1].astype(np.float32) / z
    u = x * np.float32(fx) + np.float32(cx)
    v = y * np.float32(fy) + np.float32(cy)
    return np.stack([u, v], axis=-1)


def lift_2d_tracks_to_world(
    *,
    tracks_xy: np.ndarray,
    depth_source: DepthSource,
    intrinsics_fx_fy_cx_cy: np.ndarray,
    poses_c2w: np.ndarray,
    min_depth: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D tracks to 3D world coordinates using per-frame depth + c2w pose.

    Args:
        tracks_xy: (T, N, 2) float pixel coordinates.
        depth_source: Depth provider returning (H, W) metric depth maps.
        intrinsics_fx_fy_cx_cy: (T, 4) intrinsics per frame: [fx, fy, cx, cy].
        poses_c2w: (T, 4, 4) camera-to-world matrices per frame.
        min_depth: depths <= min_depth are treated as invalid.

    Returns:
        xyz_world: (T, N, 3) float32, nan where invalid.
        valid: (T, N) bool mask (True where depth finite + >min_depth).
    """
    tracks_xy = np.asarray(tracks_xy, dtype=np.float32)
    t, n, _ = tracks_xy.shape

    xyz_world = np.full((t, n, 3), np.nan, dtype=np.float32)
    valid = np.zeros((t, n), dtype=bool)

    for frame_idx in range(t):
        depth_map = depth_source.get_depth(frame_idx)
        depths = _sample_depth_bilinear(depth_map.astype(np.float32), tracks_xy[frame_idx])
        ok = np.isfinite(depths) & (depths > np.float32(min_depth))

        fx, fy, cx, cy = [float(v) for v in intrinsics_fx_fy_cx_cy[frame_idx]]
        xyz_cam = unproject_pinhole(tracks_xy[frame_idx], depths, fx=fx, fy=fy, cx=cx, cy=cy)

        c2w = poses_c2w[frame_idx].astype(np.float32)
        r = c2w[:3, :3]
        tvec = c2w[:3, 3]
        xyz = xyz_cam @ r.T + tvec[None]

        xyz_world[frame_idx, ok] = xyz[ok]
        valid[frame_idx, ok] = True

    return xyz_world, valid

