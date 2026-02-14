"""DAVIS-style segmentation metrics (J mean IoU, F boundary measure).

This is a lightweight, self-contained implementation intended for quick
experiments and regressions. It does not depend on the official DAVIS eval
package.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore


def _require_cv2():  # type: ignore[no-untyped-def]
    if cv2 is None:  # pragma: no cover
        raise ModuleNotFoundError("OpenCV (cv2) is required for DAVIS boundary metrics.")
    return cv2


def compute_iou(mask_a_bool: np.ndarray, mask_b_bool: np.ndarray) -> float:
    """Compute IoU between two boolean masks."""
    a = np.asarray(mask_a_bool).astype(bool, copy=False)
    b = np.asarray(mask_b_bool).astype(bool, copy=False)
    if a.shape != b.shape:
        raise ValueError(f"mask shapes must match, got {a.shape} vs {b.shape}")
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else (float(inter) / float(union))


def mean_iou_video(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean IoU over frames (DAVIS J)."""
    pred_b = np.asarray(pred).astype(bool)
    gt_b = np.asarray(gt).astype(bool)
    if pred_b.shape != gt_b.shape:
        raise ValueError(f"pred and gt shapes must match, got {pred_b.shape} vs {gt_b.shape}")
    t = int(pred_b.shape[0])
    ious = [compute_iou(pred_b[i], gt_b[i]) for i in range(t)]
    return float(np.mean(np.asarray(ious, dtype=np.float32)))


def mask_to_boundary(mask_bool: np.ndarray) -> np.ndarray:
    """Extract a 1-pixel boundary map from a boolean mask."""
    cv2_ = _require_cv2()
    m = np.asarray(mask_bool).astype(np.uint8, copy=False)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2D, got {m.shape}")
    if int(m.max()) == 0:
        return np.zeros_like(m, dtype=bool)

    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2_.erode(m, kernel, iterations=1)
    boundary = (m > 0) & (eroded == 0)
    return np.asarray(boundary, dtype=bool)


def _tol_px(mask_hw: Tuple[int, int], *, bound_th: float) -> int:
    h, w = int(mask_hw[0]), int(mask_hw[1])
    diag = float((h * h + w * w) ** 0.5)
    return int(max(1, round(float(bound_th) * diag)))


def boundary_f_measure(pred_mask: np.ndarray, gt_mask: np.ndarray, *, bound_th: float = 0.008) -> float:
    """Boundary F-measure (DAVIS F).

    Args:
        pred_mask: (H,W) bool/0-1 mask.
        gt_mask: (H,W) bool/0-1 mask.
        bound_th: Boundary matching tolerance as a fraction of the image diagonal.
    """
    cv2_ = _require_cv2()

    pred = np.asarray(pred_mask).astype(bool, copy=False)
    gt = np.asarray(gt_mask).astype(bool, copy=False)
    if pred.shape != gt.shape:
        raise ValueError(f"pred and gt shapes must match, got {pred.shape} vs {gt.shape}")

    pb = mask_to_boundary(pred)
    gb = mask_to_boundary(gt)

    if not pb.any() and not gb.any():
        return 1.0
    if not pb.any() or not gb.any():
        return 0.0

    tol = _tol_px(pred.shape, bound_th=float(bound_th))

    # distanceTransform expects 0 on "features". So we invert boundary maps.
    dist_g = cv2_.distanceTransform((~gb).astype(np.uint8), distanceType=cv2_.DIST_L2, maskSize=3)
    dist_p = cv2_.distanceTransform((~pb).astype(np.uint8), distanceType=cv2_.DIST_L2, maskSize=3)

    match_p = pb & (dist_g <= float(tol))
    match_g = gb & (dist_p <= float(tol))

    precision = float(match_p.sum()) / float(max(1, int(pb.sum())))
    recall = float(match_g.sum()) / float(max(1, int(gb.sum())))
    if precision + recall <= 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def mean_boundary_f_video(pred: np.ndarray, gt: np.ndarray, *, bound_th: float = 0.008) -> float:
    """Mean boundary F over frames."""
    pred_b = np.asarray(pred).astype(bool)
    gt_b = np.asarray(gt).astype(bool)
    if pred_b.shape != gt_b.shape:
        raise ValueError(f"pred and gt shapes must match, got {pred_b.shape} vs {gt_b.shape}")
    t = int(pred_b.shape[0])
    fs = [boundary_f_measure(pred_b[i], gt_b[i], bound_th=float(bound_th)) for i in range(t)]
    return float(np.mean(np.asarray(fs, dtype=np.float32)))

