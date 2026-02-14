"""SAMv2 (SAM2) + ReTracker joint mask fusion utilities.

This module intentionally has **no** dependency on SAM2. It implements the
geometry + mask post-processing primitives used by the joint engine.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore


def _require_cv2() -> "cv2":  # type: ignore[name-defined]
    if cv2 is None:  # pragma: no cover
        raise ModuleNotFoundError("OpenCV (cv2) is required for SAMv2 fusion utilities.")
    return cv2


def compute_point_support(mask_bool: np.ndarray, points_xy: np.ndarray, *, clamp: bool = True) -> float:
    """Return the fraction of points that fall inside the mask."""
    mask = np.asarray(mask_bool).astype(bool, copy=False)
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.size == 0:
        return 0.0
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_xy must be (N,2) in (x,y) order, got {pts.shape}")

    h, w = int(mask.shape[0]), int(mask.shape[1])
    xs = np.round(pts[:, 0]).astype(np.int32)
    ys = np.round(pts[:, 1]).astype(np.int32)

    if clamp:
        xs = np.clip(xs, 0, max(0, w - 1))
        ys = np.clip(ys, 0, max(0, h - 1))
        inside = mask[ys, xs]
        return float(np.mean(inside.astype(np.float32)))

    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(valid):
        return 0.0
    inside = np.zeros((pts.shape[0],), dtype=bool)
    inside[valid] = mask[ys[valid], xs[valid]]
    return float(np.mean(inside.astype(np.float32)))


def compute_mask_iou(mask_a_bool: np.ndarray, mask_b_bool: np.ndarray) -> float:
    """Compute IoU between two boolean masks."""
    a = np.asarray(mask_a_bool).astype(bool, copy=False)
    b = np.asarray(mask_b_bool).astype(bool, copy=False)
    if a.shape != b.shape:
        raise ValueError(f"mask shapes must match, got {a.shape} vs {b.shape}")
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else (float(inter) / float(union))


def select_cc_by_point_support(mask_bool: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """Pick the connected component that has the most supporting points.

    Tie-breaker: larger component area.
    """
    cv2_ = _require_cv2()

    mask = np.asarray(mask_bool).astype(bool, copy=False)
    if mask.size == 0:
        return mask.copy()

    mask_u8 = mask.astype(np.uint8) * 255
    num, labels, stats, _ = cv2_.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return mask.copy()

    pts = np.asarray(points_xy, dtype=np.float32)
    h, w = int(mask.shape[0]), int(mask.shape[1])

    # Count points per component.
    counts = np.zeros((num,), dtype=np.int32)
    if pts.size != 0:
        xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, max(0, w - 1))
        ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, max(0, h - 1))
        lbls = labels[ys, xs].astype(np.int32, copy=False)
        # Ignore background label 0.
        for lbl in lbls.tolist():
            if lbl > 0:
                counts[lbl] += 1

    areas = stats[:, cv2_.CC_STAT_AREA].astype(np.int32, copy=False)

    if int(np.max(counts[1:])) == 0:
        # No point support: pick largest component by area.
        best_lbl = int(np.argmax(areas[1:]) + 1)
    else:
        # Best by point count, tie-break by area.
        best_count = int(np.max(counts[1:]))
        cand = np.where(counts == best_count)[0]
        cand = cand[cand > 0]
        if cand.size == 1:
            best_lbl = int(cand[0])
        else:
            best_lbl = int(cand[np.argmax(areas[cand])])

    return (labels == best_lbl)


def filter_cc_by_point_support(mask_bool: np.ndarray, points_xy: np.ndarray, *, min_points: int = 1) -> np.ndarray:
    """Keep all connected components that have at least `min_points` supporting points.

    This is a *conservative* alternative to :func:`select_cc_by_point_support` that
    avoids dropping disconnected-but-valid object parts when the mask contains
    multiple components.

    Fallback: if no component meets the threshold, return the original mask.
    """
    cv2_ = _require_cv2()

    mask = np.asarray(mask_bool).astype(bool, copy=False)
    if mask.size == 0:
        return mask.copy()

    mask_u8 = mask.astype(np.uint8) * 255
    num, labels, _, _ = cv2_.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return mask.copy()

    pts = np.asarray(points_xy, dtype=np.float32)
    h, w = int(mask.shape[0]), int(mask.shape[1])
    counts = np.zeros((num,), dtype=np.int32)
    if pts.size != 0:
        xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, max(0, w - 1))
        ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, max(0, h - 1))
        lbls = labels[ys, xs].astype(np.int32, copy=False)
        for lbl in lbls.tolist():
            if lbl > 0:
                counts[lbl] += 1

    keep = np.zeros_like(mask, dtype=bool)
    thr = int(max(1, min_points))
    for lbl in range(1, int(num)):
        if int(counts[lbl]) >= thr:
            keep |= (labels == lbl)

    if not keep.any():
        return mask.copy()

    return keep


def filter_cc_by_point_support_or_distance(
    mask_bool: np.ndarray,
    points_xy: np.ndarray,
    *,
    min_points: int = 1,
    max_dist_px: Optional[float] = None,
) -> np.ndarray:
    """Keep CCs that are supported by points or are close to the point set.

    Motivation: point sampling can miss thin/disconnected parts of the object (e.g. bike+rider),
    so "point-in-mask" alone can be too aggressive. This variant keeps any CC that either:
    - contains at least `min_points` points, OR
    - has minimum distance to any point <= `max_dist_px`.

    Fallback: if no component meets the threshold, return the original mask.
    """
    cv2_ = _require_cv2()

    mask = np.asarray(mask_bool).astype(bool, copy=False)
    if mask.size == 0:
        return mask.copy()

    mask_u8 = mask.astype(np.uint8) * 255
    num, labels, stats, _ = cv2_.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return mask.copy()

    pts = np.asarray(points_xy, dtype=np.float32)
    h, w = int(mask.shape[0]), int(mask.shape[1])

    # Count points per component.
    counts = np.zeros((num,), dtype=np.int32)
    if pts.size != 0:
        xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, max(0, w - 1))
        ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, max(0, h - 1))
        lbls = labels[ys, xs].astype(np.int32, copy=False)
        for lbl in lbls.tolist():
            if lbl > 0:
                counts[lbl] += 1

    # Optional: min distance from each CC to the point set.
    min_dists = np.full((num,), np.inf, dtype=np.float32)
    use_dist = (max_dist_px is not None) and (pts.size != 0)
    if use_dist:
        img = np.ones((h, w), dtype=np.uint8)
        xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, max(0, w - 1))
        ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, max(0, h - 1))
        img[ys, xs] = 0
        dist = cv2_.distanceTransform(img, distanceType=cv2_.DIST_L2, maskSize=3)

        for lbl in range(1, int(num)):
            x = int(stats[lbl, cv2_.CC_STAT_LEFT])
            y = int(stats[lbl, cv2_.CC_STAT_TOP])
            ww = int(stats[lbl, cv2_.CC_STAT_WIDTH])
            hh = int(stats[lbl, cv2_.CC_STAT_HEIGHT])
            if ww <= 0 or hh <= 0:
                continue
            sub_labels = labels[y : y + hh, x : x + ww]
            m = (sub_labels == lbl)
            if not np.any(m):
                continue
            sub_dist = dist[y : y + hh, x : x + ww]
            min_dists[lbl] = float(np.min(sub_dist[m]))

    keep = np.zeros_like(mask, dtype=bool)
    thr = int(max(1, min_points))
    for lbl in range(1, int(num)):
        if int(counts[lbl]) >= thr:
            keep |= (labels == lbl)
            continue
        if use_dist and float(min_dists[lbl]) <= float(max_dist_px):
            keep |= (labels == lbl)

    if not keep.any():
        return mask.copy()

    return keep


def estimate_affine_inliers(
    prev_xy: np.ndarray,
    curr_xy: np.ndarray,
    *,
    ransac_thresh_px: float = 3.0,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Estimate a 2x3 affine (similarity) transform using RANSAC and return inliers."""
    cv2_ = _require_cv2()

    p0 = np.asarray(prev_xy, dtype=np.float32)
    p1 = np.asarray(curr_xy, dtype=np.float32)
    if p0.shape != p1.shape or p0.ndim != 2 or p0.shape[1] != 2:
        raise ValueError(f"prev_xy and curr_xy must both be (N,2), got {p0.shape} vs {p1.shape}")

    n = int(p0.shape[0])
    if n < 3:
        return None, np.zeros((n,), dtype=bool)

    A, inliers = cv2_.estimateAffinePartial2D(
        p0,
        p1,
        method=cv2_.RANSAC,
        ransacReprojThreshold=float(ransac_thresh_px),
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )

    if inliers is None:
        return (None if A is None else np.asarray(A, dtype=np.float32)), np.zeros((n,), dtype=bool)

    inl = np.asarray(inliers).reshape(-1).astype(bool)
    return (None if A is None else np.asarray(A, dtype=np.float32)), inl


def warp_mask(mask_bool: np.ndarray, A_2x3: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """Warp a boolean mask with a 2x3 affine matrix (nearest-neighbor)."""
    cv2_ = _require_cv2()

    mask = np.asarray(mask_bool).astype(np.uint8, copy=False) * 255
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    warped = cv2_.warpAffine(
        mask,
        np.asarray(A_2x3, dtype=np.float32),
        dsize=(out_w, out_h),
        flags=cv2_.INTER_NEAREST,
        borderMode=cv2_.BORDER_CONSTANT,
        borderValue=0,
    )
    return (warped > 0)


def postprocess_mask(
    mask_bool: np.ndarray,
    *,
    close_ks: int = 5,
    open_ks: int = 0,
    min_area: int = 0,
) -> np.ndarray:
    """Simple morphology + small-component removal."""
    cv2_ = _require_cv2()

    mask = np.asarray(mask_bool).astype(np.uint8, copy=False) * 255

    if int(close_ks) > 0:
        k = int(close_ks)
        kernel = np.ones((k, k), dtype=np.uint8)
        mask = cv2_.morphologyEx(mask, cv2_.MORPH_CLOSE, kernel)

    if int(open_ks) > 0:
        k = int(open_ks)
        kernel = np.ones((k, k), dtype=np.uint8)
        mask = cv2_.morphologyEx(mask, cv2_.MORPH_OPEN, kernel)

    if int(min_area) > 0:
        num, labels, stats, _ = cv2_.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask, dtype=np.uint8)
        for lbl in range(1, int(num)):
            area = int(stats[lbl, cv2_.CC_STAT_AREA])
            if area >= int(min_area):
                keep[labels == lbl] = 255
        mask = keep

    return (mask > 0)


def point_distance_gate(
    out_hw: Tuple[int, int],
    points_xy: np.ndarray,
    *,
    thr_px: float,
) -> np.ndarray:
    """Return a boolean gate mask where pixels are within `thr_px` of any point.

    This is useful as a conservative way to remove far-away false positives when
    the tracked points are reliable.
    """
    cv2_ = _require_cv2()

    h, w = int(out_hw[0]), int(out_hw[1])
    gate = np.ones((h, w), dtype=bool)

    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.size == 0:
        return gate

    xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, max(0, w - 1))
    ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, max(0, h - 1))

    # OpenCV distanceTransform computes distance to nearest zero pixel.
    img = np.ones((h, w), dtype=np.uint8)
    img[ys, xs] = 0
    dist = cv2_.distanceTransform(img, distanceType=cv2_.DIST_L2, maskSize=3)
    gate = dist <= float(thr_px)
    return np.asarray(gate, dtype=bool)
