from __future__ import annotations

import numpy as np

from .lift import DepthSource, _sample_depth_bilinear, project_pinhole


def compute_static_world_gt_tracks(
    *,
    points_world: np.ndarray,
    poses_c2w: np.ndarray,
    intrinsics_fx_fy_cx_cy: np.ndarray,
    depth_source: DepthSource,
    depth_consistency_threshold: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate pseudo-GT 2D tracks by projecting static world points into each frame.

    This assumes the points are static in the world frame defined by VIPE's
    camera-to-world poses. Visibility is decided by a simple depth consistency
    check against the per-frame depth map.

    Returns:
        tracks_xy_gt: (T, N, 2) float32 with nan where not visible.
        visible: (T, N) bool visibility mask.
    """
    points_world = np.asarray(points_world, dtype=np.float32)
    t = int(poses_c2w.shape[0])
    n = int(points_world.shape[0])

    tracks_xy = np.full((t, n, 2), np.nan, dtype=np.float32)
    visible = np.zeros((t, n), dtype=bool)

    pts_h = np.concatenate([points_world, np.ones((n, 1), dtype=np.float32)], axis=1)  # (N, 4)

    for frame_idx in range(t):
        depth_map = depth_source.get_depth(frame_idx).astype(np.float32)
        h, w = depth_map.shape[:2]

        c2w = poses_c2w[frame_idx].astype(np.float32)
        w2c = np.linalg.inv(c2w).astype(np.float32)

        pts_cam_h = (w2c @ pts_h.T).T  # (N, 4)
        pts_cam = pts_cam_h[:, :3]
        z = pts_cam[:, 2]

        ok_z = z > 1e-6

        fx, fy, cx, cy = [float(v) for v in intrinsics_fx_fy_cx_cy[frame_idx]]
        xy = project_pinhole(pts_cam, fx=fx, fy=fy, cx=cx, cy=cy)

        in_bounds = (
            (xy[:, 0] >= 0.0)
            & (xy[:, 0] <= float(w - 1))
            & (xy[:, 1] >= 0.0)
            & (xy[:, 1] <= float(h - 1))
        )

        ok = ok_z & in_bounds
        if not np.any(ok):
            continue

        depth_samp = _sample_depth_bilinear(depth_map, xy)
        ok_depth = np.isfinite(depth_samp) & (np.abs(depth_samp - z) <= float(depth_consistency_threshold))

        ok = ok & ok_depth
        tracks_xy[frame_idx, ok] = xy[ok].astype(np.float32)
        visible[frame_idx, ok] = True

    return tracks_xy, visible

