from __future__ import annotations

import torch


def test_fit_affine_irls_recovers_translation_with_outliers() -> None:
    torch.manual_seed(0)

    # Synthetic correspondences: mostly a single affine (translation) with some outliers.
    b, n = 2, 200
    src = torch.rand(b, n, 2) * 200.0
    true_t = torch.tensor([[15.0, -7.0], [-12.0, 9.0]])
    dst = src + true_t[:, None, :]

    # Small observation noise.
    dst = dst + torch.randn_like(dst) * 0.2

    # Inject outliers: large random offsets on 20% points.
    outlier_mask = torch.rand(b, n) < 0.2
    dst[outlier_mask] = dst[outlier_mask] + torch.randn_like(dst[outlier_mask]) * 50.0

    w0 = torch.ones(b, n)

    from retracker.models.utils.group_prior import apply_affine, fit_affine_irls

    a = fit_affine_irls(src, dst, w0, iters=3, huber_delta=4.0, reg=1e-3)
    pred = apply_affine(a, src)

    # Evaluate only on inliers.
    inlier_mask = ~outlier_mask
    inlier_err = (pred[inlier_mask] - dst[inlier_mask]).norm(dim=-1).mean()
    assert float(inlier_err) < 1.0


def test_build_spatial_bias_peaks_near_offset() -> None:
    from retracker.models.utils.group_prior import build_local_grid, build_spatial_bias

    w = 7
    grid = build_local_grid(w, device=torch.device("cpu"), dtype=torch.float32)  # [49,2]
    offset = torch.tensor([[[1.2, -2.4]]])  # [B=1,N=1,2] in grid units
    bias = build_spatial_bias(offset, grid, sigma=1.0)  # [1,1,49]

    peak_idx = int(bias.view(-1).argmax().item())
    peak_xy = grid[peak_idx]

    # Nearest integer to (1.2, -2.4) is (1, -2) for our grid.
    assert torch.allclose(peak_xy, torch.tensor([1.0, -2.0]), atol=1e-5)

