"""Utilities for building simple geometric group priors.

This module is intentionally lightweight (torch-only) so it can be imported at
runtime without pulling in heavy training dependencies.
"""

from __future__ import annotations

import torch


def build_local_grid(w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build a flattened (x, y) grid for a WxW local patch.

    Coordinates follow `HybridDenseDecoder.local_grid`:
    x in [-r, r], y in [-r, r], with r = w//2, flattened in row-major order.
    """
    r = w // 2
    coords = torch.linspace(-r, r, w, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)


def apply_affine(a: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply a 2x3 affine matrix to 2D points.

    Args:
        a: [B, 2, 3] affine matrices.
        pts: [B, N, 2] points.
    """
    b, n, _ = pts.shape
    ones = torch.ones((b, n, 1), device=pts.device, dtype=pts.dtype)
    x = torch.cat([pts, ones], dim=-1)  # [B,N,3]
    return x @ a.transpose(1, 2)  # [B,N,2]


def _fit_affine_weighted(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor, reg: float) -> torch.Tensor:
    """Weighted least squares affine fit.

    Args:
        src/dst: [B, K, 2]
        w: [B, K] non-negative weights
        reg: Tikhonov regularization on (X^T W X)
    Returns:
        a: [B, 2, 3]
    """
    if src.shape != dst.shape:
        raise ValueError(f"src/dst shape mismatch: {tuple(src.shape)} vs {tuple(dst.shape)}")

    b, k, _ = src.shape
    dtype_in = src.dtype

    src_f = src.float()
    dst_f = dst.float()
    w_f = w.float().clamp_min(0.0)

    ones = torch.ones((b, k, 1), device=src.device, dtype=src_f.dtype)
    x = torch.cat([src_f, ones], dim=-1)  # [B,K,3]
    w_col = w_f.unsqueeze(-1)  # [B,K,1]

    xw = x * w_col
    xtwx = x.transpose(1, 2) @ xw  # [B,3,3]
    if reg > 0:
        eye = torch.eye(3, device=src.device, dtype=src_f.dtype).unsqueeze(0).expand(b, -1, -1)
        xtwx = xtwx + reg * eye

    y_w = dst_f * w_col
    xtwy = x.transpose(1, 2) @ y_w  # [B,3,2]

    a_t = torch.linalg.solve(xtwx, xtwy)  # [B,3,2]
    a = a_t.transpose(1, 2)  # [B,2,3]
    return a.to(dtype_in)


def fit_affine_irls(
    src: torch.Tensor,
    dst: torch.Tensor,
    w0: torch.Tensor,
    *,
    iters: int = 3,
    huber_delta: float = 4.0,
    reg: float = 1e-3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Robust affine fit via Iteratively Reweighted Least Squares (IRLS).

    This is a simple, GPU-friendly alternative to RANSAC.

    Args:
        src/dst: [B, K, 2]
        w0: [B, K] initial weights (e.g., texture score), can be all-ones.
        iters: number of IRLS rounds.
        huber_delta: Huber delta in *pixel* units.
        reg: regularization for numerical stability.
    Returns:
        a: [B, 2, 3] affine matrices.
    """
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")

    w = w0
    a = _fit_affine_weighted(src, dst, w, reg=reg)
    base_w = w0

    for _ in range(iters - 1):
        pred = apply_affine(a, src)
        r = (pred - dst).norm(dim=-1)  # [B,K]
        huber_w = torch.where(r <= huber_delta, torch.ones_like(r), huber_delta / (r + eps))
        w = (base_w * huber_w).clamp_min(0.0)
        a = _fit_affine_weighted(src, dst, w, reg=reg)

    return a


def build_spatial_bias(offset: torch.Tensor, grid: torch.Tensor, *, sigma: float = 1.5) -> torch.Tensor:
    """Build a per-point log-bias over patch positions.

    Args:
        offset: [B, N, 2] desired offset in patch grid units (x, y).
        grid: [WW, 2] flattened patch grid, e.g. from `build_local_grid`.
        sigma: Gaussian std in grid units.
    Returns:
        bias: [B, N, WW] where larger = more preferred.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    diff = grid.view(1, 1, -1, 2) - offset.unsqueeze(2)  # [B,N,WW,2]
    dist2 = (diff * diff).sum(dim=-1)  # [B,N,WW]
    return -dist2 / (2.0 * float(sigma) ** 2)

