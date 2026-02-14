from __future__ import annotations

import numpy as np


def _interp_1d(idx: np.ndarray, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate 1D values at all indices using only valid points (fills ends with edge values)."""
    if x.shape != valid.shape:
        raise ValueError(f"x/valid shape mismatch: {x.shape} vs {valid.shape}")
    if not bool(valid.any()):
        return np.full_like(x, np.nan, dtype=np.float32)

    valid_idx = idx[valid]
    valid_vals = x[valid].astype(np.float32)
    out = np.interp(idx.astype(np.float32), valid_idx.astype(np.float32), valid_vals).astype(np.float32)
    return out


def _hampel_outliers_xyz(
    xyz: np.ndarray,
    valid: np.ndarray,
    *,
    window: int,
    n_sigmas: float,
    min_valid_in_window: int,
    eps: float = 1e-6,
) -> np.ndarray:
    """Hampel-style outlier detection on 3D points using a sliding window median."""
    t = int(xyz.shape[0])
    half = int(window // 2)
    outliers = np.zeros((t,), dtype=bool)

    for i in range(t):
        if not bool(valid[i]):
            continue
        start = max(0, i - half)
        end = min(t, i + half + 1)
        win_valid = valid[start:end]
        if int(win_valid.sum()) < int(min_valid_in_window):
            continue

        win_xyz = xyz[start:end][win_valid]
        median = np.median(win_xyz, axis=0)
        dev = np.linalg.norm(win_xyz - median[None, :], axis=1)
        med_dev = float(np.median(dev))
        mad = float(np.median(np.abs(dev - med_dev)))
        sigma = 1.4826 * mad

        d = float(np.linalg.norm(xyz[i] - median))
        if sigma <= eps:
            outliers[i] = d > eps
        else:
            outliers[i] = d > float(n_sigmas) * sigma

    return outliers


def smooth_xyz_world_tracks(
    xyz_world: np.ndarray,
    valid: np.ndarray,
    *,
    window: int = 11,
    n_sigmas: float = 3.0,
    min_valid_in_window: int = 3,
    polyorder: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Temporal smoothing + robust outlier rejection for 3D tracks.

    Args:
        xyz_world: (T, N, 3) float array (nan allowed).
        valid: (T, N) bool mask for valid 3D points.
        window: sliding window length (odd recommended).
        n_sigmas: outlier threshold in robust sigma units (Hampel-style).
        min_valid_in_window: minimum valid frames required to score outliers.
        polyorder: Savitzky-Golay polynomial order (used after interpolation).

    Returns:
        xyz_smooth: (T, N, 3) float32 (always filled where any valid exists).
        valid_smooth: (T, N) bool = valid & ~outliers.
        outliers: (T, N) bool.
    """
    xyz_world = np.asarray(xyz_world, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if xyz_world.ndim != 3 or xyz_world.shape[2] != 3:
        raise ValueError(f"Expected xyz_world shaped (T,N,3); got {xyz_world.shape}")
    if valid.shape != xyz_world.shape[:2]:
        raise ValueError(f"valid shape mismatch: {valid.shape} vs {xyz_world.shape[:2]}")

    t, n, _ = xyz_world.shape
    idx = np.arange(t, dtype=np.int64)

    window = int(window)
    if window < 3:
        window = 3
    if window % 2 == 0:
        window += 1

    # Clamp smoothing window to sequence length (must be odd).
    if window > t:
        window = t if (t % 2 == 1) else max(3, t - 1)

    outliers = np.zeros((t, n), dtype=bool)
    valid_smooth = valid & np.isfinite(xyz_world).all(axis=-1)

    for j in range(n):
        outliers[:, j] = _hampel_outliers_xyz(
            xyz_world[:, j, :],
            valid_smooth[:, j],
            window=window,
            n_sigmas=float(n_sigmas),
            min_valid_in_window=int(min_valid_in_window),
        )

    valid_smooth = valid_smooth & ~outliers

    xyz_interp = np.full_like(xyz_world, np.nan, dtype=np.float32)
    for j in range(n):
        v = valid_smooth[:, j]
        if not bool(v.any()):
            continue
        for d in range(3):
            xyz_interp[:, j, d] = _interp_1d(idx, xyz_world[:, j, d], v)

    xyz_smooth = xyz_interp.copy()
    if window >= 3 and window <= t:
        from scipy.signal import savgol_filter  # lazy import (scipy is a core dependency)

        p = min(int(polyorder), int(window) - 1)
        for j in range(n):
            if not bool(valid_smooth[:, j].any()):
                continue
            for d in range(3):
                xyz_smooth[:, j, d] = savgol_filter(xyz_interp[:, j, d], window_length=window, polyorder=p, mode="interp")

    return xyz_smooth.astype(np.float32), valid_smooth, outliers

