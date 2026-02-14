"""SAMv2 (SAM2) + ReTracker joint inference engine.

This module implements the *algorithmic* core for joint segmentation:

- Use SAM2 automatic mask generation on frame 0 to pick a "main object".
- Sample query points inside that mask and run ReTracker to get point tracks.
- Run SAM2 video propagation from the initial mask (baseline masks).
- Fuse baseline masks using point support + RANSAC motion consistency.
- Optionally reseed SAM2 mid-video when the baseline mask loses point support.

All SAM2 imports are handled by :mod:`retracker.apps.components.sam2` and remain
lazy/optional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from retracker.apps.components.sam2 import Sam2VideoSegmenter, Sam2VideoSegmenterConfig
from retracker.apps.config.base_config import QueryConfig
from retracker.apps.config.samv2_joint_config import Samv2JointConfig
from retracker.apps.runtime.query_generator import QueryGeneratorFactory
from retracker.apps.runtime.tracker import Tracker
from retracker.apps.runtime.samv2_joint_fusion import (
    compute_mask_iou,
    compute_point_support,
    estimate_affine_inliers,
    filter_cc_by_point_support_or_distance,
    point_distance_gate,
    postprocess_mask,
    select_cc_by_point_support,
    warp_mask,
)


@dataclass
class Samv2JointOutputs:
    masks_baseline: np.ndarray  # (T,H,W) bool
    masks_joint: np.ndarray  # (T,H,W) bool
    queries_txy: np.ndarray  # (N,3) float
    tracks_xy: np.ndarray  # (T,N,2) float
    vis_scores: np.ndarray  # (T,N) float
    num_pos_points: int
    num_neg_points: int
    support_stats: List[Dict[str, Any]]
    refine_events: List[Dict[str, Any]]


def _largest_mask(masks: List[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("SAM2 returned no masks on frame 0.")
    areas = [int(np.asarray(m).astype(bool).sum()) for m in masks]
    best = int(np.argmax(np.asarray(areas)))
    return np.asarray(masks[best]).astype(bool)


def _select_foreground_mask(
    masks: List[np.ndarray],
    *,
    hw: Tuple[int, int],
    min_area_frac: float = 1e-3,
    max_area_frac: float = 0.4,
    border_weight: float = 0.5,
    center_weight: float = 0.25,
) -> np.ndarray:
    """Select a "main" object mask on frame 0.

    Heuristic goal: prefer a foreground object over a large background region.

    Strategy:
    1) Filter out tiny masks.
    2) If there exist masks with reasonable area (<= max_area_frac), prefer those.
    3) Score by (area - border_touch - distance_to_center).
    4) Fallback to the largest mask if no candidate remains.
    """
    if not masks:
        raise ValueError("SAM2 returned no masks on frame 0.")

    h, w = int(hw[0]), int(hw[1])
    denom = float(max(1, h * w))

    feats: list[tuple[float, float, float, np.ndarray]] = []
    for m in masks:
        mb = np.asarray(m).astype(bool)
        area_frac = float(mb.sum()) / denom
        if area_frac <= 0.0:
            continue

        # Border-touch ratio: background masks tend to hug borders.
        border_touch = float(mb[0, :].mean() + mb[-1, :].mean() + mb[:, 0].mean() + mb[:, -1].mean()) / 4.0

        ys, xs = np.where(mb)
        if ys.size == 0:
            continue
        cy = float(ys.mean()) / float(max(1, h - 1))
        cx = float(xs.mean()) / float(max(1, w - 1))
        center_dist = float(((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5)

        feats.append((area_frac, border_touch, center_dist, mb))

    # Filter by min area.
    feats = [f for f in feats if f[0] >= float(min_area_frac)]
    if not feats:
        return _largest_mask(masks)

    # Prefer "reasonable-sized" masks if any exist.
    reasonable = [f for f in feats if f[0] <= float(max_area_frac)]
    candidates = reasonable if reasonable else feats

    def _score(f: tuple[float, float, float, np.ndarray]) -> float:
        area, border, center = f[0], f[1], f[2]
        return float(area) - float(border_weight) * float(border) - float(center_weight) * float(center)

    best = max(candidates, key=_score)
    return np.asarray(best[3]).astype(bool)


def _box_from_points(points_xy: np.ndarray, *, pad: int, hw: Tuple[int, int]) -> np.ndarray:
    h, w = int(hw[0]), int(hw[1])
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.size == 0:
        return np.array([0, 0, w - 1, h - 1], dtype=np.float32)

    x0 = float(np.min(pts[:, 0]) - pad)
    y0 = float(np.min(pts[:, 1]) - pad)
    x1 = float(np.max(pts[:, 0]) + pad)
    y1 = float(np.max(pts[:, 1]) + pad)
    x0 = float(np.clip(x0, 0, max(0, w - 1)))
    y0 = float(np.clip(y0, 0, max(0, h - 1)))
    x1 = float(np.clip(x1, 0, max(0, w - 1)))
    y1 = float(np.clip(y1, 0, max(0, h - 1)))
    if x1 <= x0:
        x1 = min(float(w - 1), x0 + 1.0)
    if y1 <= y0:
        y1 = min(float(h - 1), y0 + 1.0)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _default_neg_points(box_xyxy: np.ndarray, *, pad: int, hw: Tuple[int, int]) -> np.ndarray:
    h, w = int(hw[0]), int(hw[1])
    x0, y0, x1, y1 = [float(v) for v in box_xyxy.tolist()]
    x0n = float(np.clip(x0 - pad, 0, max(0, w - 1)))
    y0n = float(np.clip(y0 - pad, 0, max(0, h - 1)))
    x1n = float(np.clip(x1 + pad, 0, max(0, w - 1)))
    y1n = float(np.clip(y1 + pad, 0, max(0, h - 1)))
    mx = 0.5 * (x0n + x1n)
    my = 0.5 * (y0n + y1n)
    pts = np.array(
        [
            [x0n, y0n],
            [x1n, y0n],
            [x0n, y1n],
            [x1n, y1n],
            [x0n, my],
            [x1n, my],
            [mx, y0n],
            [mx, y1n],
        ],
        dtype=np.float32,
    )
    return pts


def _box_from_mask(mask_bool: np.ndarray, *, pad: int, hw: Tuple[int, int]) -> np.ndarray:
    h, w = int(hw[0]), int(hw[1])
    m = np.asarray(mask_bool).astype(bool, copy=False)
    if not m.any():
        return np.array([0, 0, w - 1, h - 1], dtype=np.float32)

    ys, xs = np.where(m)
    x0 = float(np.min(xs) - pad)
    y0 = float(np.min(ys) - pad)
    x1 = float(np.max(xs) + pad)
    y1 = float(np.max(ys) + pad)
    x0 = float(np.clip(x0, 0, max(0, w - 1)))
    y0 = float(np.clip(y0, 0, max(0, h - 1)))
    x1 = float(np.clip(x1, 0, max(0, w - 1)))
    y1 = float(np.clip(y1, 0, max(0, h - 1)))
    if x1 <= x0:
        x1 = min(float(w - 1), x0 + 1.0)
    if y1 <= y0:
        y1 = min(float(h - 1), y0 + 1.0)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _sample_negative_points(
    mask_bool: np.ndarray,
    *,
    num_points: int,
    box_pad: int,
    min_dist_px: int,
    rng_seed: int = 0,
) -> np.ndarray:
    """Sample background points near the object for leakage detection."""
    m = np.asarray(mask_bool).astype(bool, copy=False)
    h, w = int(m.shape[0]), int(m.shape[1])
    if int(num_points) <= 0 or h <= 0 or w <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    # Sample within an expanded bbox around the object.
    box = _box_from_mask(m, pad=int(box_pad), hw=(h, w))
    x0, y0, x1, y1 = [int(round(v)) for v in box.tolist()]
    x0 = int(np.clip(x0, 0, max(0, w - 1)))
    y0 = int(np.clip(y0, 0, max(0, h - 1)))
    x1 = int(np.clip(x1, 0, max(0, w - 1)))
    y1 = int(np.clip(y1, 0, max(0, h - 1)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2), dtype=np.float32)

    dist = None
    if int(min_dist_px) > 0:
        try:
            import cv2  # type: ignore
        except Exception:
            cv2 = None  # type: ignore
        if cv2 is not None:
            img = np.ones((h, w), dtype=np.uint8)
            img[m] = 0
            dist = cv2.distanceTransform(img, distanceType=cv2.DIST_L2, maskSize=3)

    rng = np.random.default_rng(int(rng_seed))
    pts: list[tuple[int, int]] = []
    max_tries = int(max(2000, int(num_points) * 200))

    for _ in range(max_tries):
        x = int(rng.integers(x0, x1 + 1))
        y = int(rng.integers(y0, y1 + 1))
        if m[y, x]:
            continue
        if dist is not None and float(dist[y, x]) < float(min_dist_px):
            continue
        pts.append((x, y))
        if len(pts) >= int(num_points):
            break

    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.asarray(pts, dtype=np.float32)
    return arr[: int(num_points)]


class Samv2JointEngine:
    """Run SAM2 baseline + ReTracker tracks and fuse masks."""

    def __init__(self, cfg: Samv2JointConfig):
        self.cfg = cfg

        self.tracker = Tracker(cfg.retracker)
        self.sam2 = Sam2VideoSegmenter(
            Sam2VideoSegmenterConfig(
                ckpt_path=cfg.sam2.ckpt_path,
                model_cfg=cfg.sam2.model_cfg,
                device=cfg.sam2.device,
                amg_points_per_side=cfg.sam2.amg_points_per_side,
                amg_pred_iou_thresh=cfg.sam2.amg_pred_iou_thresh,
                amg_stability_score_thresh=cfg.sam2.amg_stability_score_thresh,
                offload_video_to_cpu=cfg.sam2.offload_video_to_cpu,
                offload_state_to_cpu=cfg.sam2.offload_state_to_cpu,
            )
        )

        qcfg = QueryConfig(strategy=str(cfg.fusion.query_strategy), initial_frame=0, use_mask_filter=True)
        self.query_generator = QueryGeneratorFactory.create(qcfg)

    def _reseed_mask(
        self,
        *,
        frame_rgb_uint8: np.ndarray,
        points_xy: np.ndarray,
        hw: Tuple[int, int],
    ) -> np.ndarray:
        """Run SAM2 image predictor and choose the best mask by (support, pred_iou)."""
        fusion = self.cfg.fusion
        pts = np.asarray(points_xy, dtype=np.float32)
        box_xyxy = _box_from_points(pts, pad=int(fusion.reseed_box_pad), hw=hw)

        # Pos: subset of tracked points (deterministic selection).
        k_pos = int(max(0, fusion.reseed_k_pos))
        if pts.shape[0] <= k_pos:
            pos = pts
        elif k_pos == 0:
            pos = np.zeros((0, 2), dtype=np.float32)
        else:
            idx = np.linspace(0, pts.shape[0] - 1, num=k_pos).round().astype(np.int64)
            pos = pts[idx]

        # Neg: fixed anchors around the box.
        neg_all = _default_neg_points(box_xyxy, pad=int(fusion.reseed_box_pad), hw=hw)
        k_neg = int(max(0, fusion.reseed_k_neg))
        neg = neg_all[: min(k_neg, neg_all.shape[0])]

        point_coords = np.concatenate([pos, neg], axis=0) if (pos.size or neg.size) else None
        point_labels = None
        if point_coords is not None:
            point_labels = np.concatenate(
                [
                    np.ones((pos.shape[0],), dtype=np.int64),
                    np.zeros((neg.shape[0],), dtype=np.int64),
                ],
                axis=0,
            )

        masks_logits, ious = self.sam2.predict_image_logits(
            frame_rgb_uint8=frame_rgb_uint8,
            point_coords=point_coords,
            point_labels=point_labels,
            box_xyxy=box_xyxy,
            multimask_output=True,
        )

        best_score = -1e9
        best_mask = None
        for i in range(int(masks_logits.shape[0])):
            m = (masks_logits[i] > 0.0)
            support = compute_point_support(m, pts)
            score = float(fusion.reseed_alpha) * float(support) + (1.0 - float(fusion.reseed_alpha)) * float(ious[i])
            if score > best_score:
                best_score = score
                best_mask = m

        if best_mask is None:
            raise RuntimeError("SAM2 reseed failed to produce any mask candidates.")

        return postprocess_mask(
            best_mask.astype(bool),
            close_ks=int(fusion.close_ks),
            open_ks=int(fusion.open_ks),
            min_area=int(fusion.min_area),
        )

    def run(
        self,
        *,
        video: torch.Tensor,
        frames_rgb_uint8: np.ndarray,
        sam2_video_path: str,
        init_mask0: Optional[np.ndarray] = None,
    ) -> Samv2JointOutputs:
        """Run joint inference.

        Args:
            video: (1,T,3,H,W) float32 tensor for ReTracker.
            frames_rgb_uint8: (T,H,W,3) uint8 RGB frames (same H,W as `video`).
            sam2_video_path: mp4 path or JPEG frame folder for SAM2.
        """
        fusion = self.cfg.fusion

        if video.ndim != 5 or video.shape[0] != 1 or video.shape[2] != 3:
            raise ValueError(f"video must be (1,T,3,H,W), got {tuple(video.shape)}")
        t = int(video.shape[1])
        h = int(video.shape[3])
        w = int(video.shape[4])
        if int(frames_rgb_uint8.shape[0]) != t or int(frames_rgb_uint8.shape[1]) != h or int(frames_rgb_uint8.shape[2]) != w:
            raise ValueError(
                f"frames_rgb_uint8 must be (T,H,W,3)==({t},{h},{w},3), got {tuple(frames_rgb_uint8.shape)}"
            )

        # 1) Get the initial object mask on frame 0.
        if init_mask0 is not None:
            main_mask0 = np.asarray(init_mask0).astype(bool)
        else:
            # SAM2 auto masks on frame 0 -> main object.
            masks0 = self.sam2.auto_segment_first_frame(frames_rgb_uint8[0])
            main_mask0 = _select_foreground_mask(masks0, hw=(h, w))
        mask0 = np.asarray(main_mask0).astype(bool, copy=True)

        # 2) Sample query points on main mask (positive foreground points).
        seg_mask = torch.from_numpy(mask0.astype(np.uint8))[None, None].float().to(video.device)
        queries_pos = self.query_generator.generate(
            video,
            seg_mask=seg_mask,
            num_points=int(fusion.num_query_points),
            max_points=int(fusion.num_query_points),
        )

        n_pos = int(queries_pos.shape[1])
        n_neg_req = int(getattr(fusion, "num_neg_points", 0))
        if n_neg_req > 0:
            neg_xy = _sample_negative_points(
                mask0,
                num_points=n_neg_req,
                box_pad=int(getattr(fusion, "neg_box_pad", 20)),
                min_dist_px=int(getattr(fusion, "neg_min_dist_px", 5)),
                rng_seed=0,
            )
            n_neg = int(neg_xy.shape[0])
            if n_neg > 0:
                neg_txy = np.concatenate(
                    [
                        np.zeros((n_neg, 1), dtype=np.float32),
                        neg_xy.astype(np.float32),
                    ],
                    axis=1,
                )
                queries_neg = torch.from_numpy(neg_txy)[None].to(
                    device=queries_pos.device, dtype=queries_pos.dtype
                )
                queries = torch.cat([queries_pos, queries_neg], dim=1)
            else:
                queries = queries_pos
                n_neg = 0
        else:
            queries = queries_pos
            n_neg = 0

        # 3) ReTracker tracking (pos + optional neg points).
        trajectories, _ = self.tracker.track(video, queries)
        vis_scores = self.tracker.get_visibility_scores()

        tracks_xy = trajectories[0].detach().cpu().numpy().astype(np.float32)  # (T,N,2)
        vis_np = vis_scores[0].detach().cpu().numpy().astype(np.float32)  # (T,N)
        queries_np = queries[0].detach().cpu().numpy().astype(np.float32)  # (N,3)

        # 4) SAM2 baseline propagation.
        state = self.sam2.init_state(video_path=sam2_video_path)
        num_frames_sam2 = int(state["num_frames"])
        if num_frames_sam2 < t:
            raise ValueError(f"SAM2 video has {num_frames_sam2} frames, but retracker video has {t}.")
        self.sam2.add_new_mask(state=state, frame_idx=0, obj_id=1, mask_bool=mask0)

        masks_baseline = np.zeros((t, h, w), dtype=bool)
        for frame_idx, obj_ids, mask_logits in self.sam2.propagate_in_video(state=state):
            fi = int(frame_idx)
            if fi >= t:
                break
            try:
                obj_i = list(obj_ids).index(1)
            except ValueError:
                continue
            masks_baseline[fi] = (mask_logits[obj_i] > 0.0).detach().cpu().numpy().astype(bool)

        masks_sam2_raw = masks_baseline.copy()
        masks_sam2_work = masks_baseline

        # 5) Fuse per-frame (optionally reseed SAM2).
        masks_joint = np.zeros_like(masks_sam2_work, dtype=bool)
        support_stats: List[Dict[str, Any]] = []
        refine_events: List[Dict[str, Any]] = []
        cooldown = 0
        num_refines = 0

        for ti in range(t):
            raw_mask = masks_sam2_raw[ti]
            base_mask = masks_sam2_work[ti]

            # Positive points drive motion estimation / support.
            pos_vis_t = vis_np[ti, :n_pos] >= float(fusion.vis_score_thr)
            if ti == 0:
                pair_vis = pos_vis_t
            else:
                pos_vis_prev = vis_np[ti - 1, :n_pos] >= float(fusion.vis_score_thr)
                pair_vis = pos_vis_t & pos_vis_prev

            # Optional negative (background) points for leakage detection.
            if n_neg > 0:
                neg_vis_t = vis_np[ti, n_pos : n_pos + n_neg] >= float(fusion.vis_score_thr)
                neg_pts_t = tracks_xy[ti, n_pos : n_pos + n_neg][neg_vis_t]
            else:
                neg_pts_t = np.zeros((0, 2), dtype=np.float32)

            a_2x3 = None
            pos_tracks_t = tracks_xy[ti, :n_pos]
            inlier_pts = pos_tracks_t[pair_vis]
            n_vis = int(pair_vis.sum())
            n_inliers = n_vis
            points_reliable = n_vis >= int(fusion.min_inliers)

            if ti > 0 and n_vis >= 3:
                a_2x3, inl = estimate_affine_inliers(
                    tracks_xy[ti - 1, :n_pos][pair_vis],
                    pos_tracks_t[pair_vis],
                    ransac_thresh_px=float(fusion.ransac_thresh_px),
                )
                n_inliers = int(np.count_nonzero(inl))
                points_reliable = (a_2x3 is not None) and (n_inliers >= int(fusion.min_inliers))
                inlier_pts = pos_tracks_t[pair_vis][inl]

            # Safe fusion: avoid modifying SAM2 masks unless points indicate drift / leakage / missing.
            fused = base_mask
            fused_source = "base"
            support_base = 0.0
            support_prior = 0.0
            neg_leak_base = 0.0
            neg_leak_joint = 0.0
            leak = False
            miss = False
            area_ratio = None
            prior_mask = None
            prior_source = None

            if points_reliable and inlier_pts.size:
                support_base = float(compute_point_support(base_mask, inlier_pts))
                # If SAM2 already agrees with tracked points, be conservative:
                # avoid introducing priors (warp-init / warp-prev) that can drift
                # and trigger false leak/miss detection. We only enable prior-based
                # logic when SAM2-point agreement is low (or when explicit negative
                # points indicate leakage).
                fuse_support_thr = float(getattr(fusion, "fuse_support_thr", 0.97))
                if neg_pts_t.size:
                    neg_leak_base = float(compute_point_support(base_mask, neg_pts_t))
                    if neg_leak_base > float(getattr(fusion, "neg_leak_thr", 0.2)):
                        leak = True

                use_priors = bool(leak) or (support_base < fuse_support_thr)
                if use_priors:
                    # Prior candidate: warp previous joint mask using point motion.
                    if ti > 0 and a_2x3 is not None and masks_joint[ti - 1].any():
                        warped_prev = warp_mask(masks_joint[ti - 1], a_2x3, out_hw=(h, w))
                        support_warp = float(compute_point_support(warped_prev, inlier_pts))
                        if support_warp >= float(getattr(fusion, "prior_support_thr", 0.9)):
                            prior_mask = warped_prev
                            prior_source = "warp_prev"
                            support_prior = float(support_warp)

                    if bool(getattr(fusion, "enable_warp_init", True)) and ti > 0:
                        # Warp the *initial* mask to the current frame using point motion from frame 0.
                        vis0 = vis_np[0, :n_pos] >= float(fusion.vis_score_thr)
                        pair_vis0 = pos_vis_t & vis0
                        if int(np.count_nonzero(pair_vis0)) >= 3:
                            a0_2x3, inl0 = estimate_affine_inliers(
                                tracks_xy[0, :n_pos][pair_vis0],
                                pos_tracks_t[pair_vis0],
                                ransac_thresh_px=float(fusion.ransac_thresh_px),
                            )
                            n_inl0 = int(np.count_nonzero(inl0))
                            if (a0_2x3 is not None) and (n_inl0 >= int(fusion.min_inliers)):
                                warped0 = warp_mask(mask0, a0_2x3, out_hw=(h, w))
                                support_warp0 = float(compute_point_support(warped0, inlier_pts))
                                if support_warp0 >= float(getattr(fusion, "prior_support_thr", 0.9)):
                                    if (prior_mask is None) or (support_warp0 > float(support_prior)):
                                        prior_mask = warped0
                                        prior_source = "warp_init"
                                        support_prior = float(support_warp0)

                    if prior_mask is not None and prior_mask.any():
                        area_prior = float(np.count_nonzero(prior_mask))
                        area_base = float(np.count_nonzero(base_mask))
                        if area_prior > 0.0:
                            ratio = float(area_base / area_prior)
                            area_ratio = ratio
                            leak = bool(leak) or (ratio > float(getattr(fusion, "leak_area_ratio_thr", 1.6)))
                            miss = ratio < float(getattr(fusion, "miss_area_ratio_thr", 0.6))
                        # If the prior explains more tracked points than SAM2, treat as "missing".
                        prior_gain = float(getattr(fusion, "prior_gain_thr", 0.02))
                        if float(support_prior) >= float(support_base) + float(prior_gain):
                            miss = True

                need_fuse = (
                    (support_base < float(fuse_support_thr))
                    or bool(leak)
                    or bool(miss)
                )

                if need_fuse:
                    candidates: list[tuple[str, np.ndarray]] = [("base", base_mask)]

                    cc_mode = str(getattr(fusion, "cc_mode", "filter")).lower()
                    if bool(leak):
                        if cc_mode == "select":
                            cc = select_cc_by_point_support(base_mask, inlier_pts)
                        else:
                            cc = filter_cc_by_point_support_or_distance(
                                base_mask,
                                inlier_pts,
                                min_points=int(getattr(fusion, "cc_min_points", 1)),
                                max_dist_px=float(getattr(fusion, "cc_max_dist_px", 15.0)),
                            )
                        candidates.append(("cc", cc))

                    if prior_mask is not None:
                        candidates.append(("prior", prior_mask))
                        leak_like = bool(leak)
                        if area_ratio is not None:
                            leak_like = leak_like or (
                                float(area_ratio) > float(getattr(fusion, "warp_and_area_ratio_thr", 1.2))
                            )
                        if bool(getattr(fusion, "enable_warp_and", False)) and leak_like:
                            candidates.append(("and", np.logical_and(base_mask, prior_mask)))
                        if bool(getattr(fusion, "enable_warp_or", False)) and bool(miss):
                            candidates.append(("or", np.logical_or(base_mask, prior_mask)))

                        if bool(leak) and bool(getattr(fusion, "enable_point_bbox_crop", False)):
                            box_xyxy = _box_from_mask(
                                prior_mask,
                                pad=int(getattr(fusion, "point_bbox_pad", 10)),
                                hw=(h, w),
                            )
                            x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy.tolist()]
                            x0 = int(np.clip(x0, 0, max(0, w - 1)))
                            y0 = int(np.clip(y0, 0, max(0, h - 1)))
                            x1 = int(np.clip(x1, 0, max(0, w - 1)))
                            y1 = int(np.clip(y1, 0, max(0, h - 1)))
                            if x1 > x0 and y1 > y0:
                                crop = np.zeros_like(base_mask, dtype=bool)
                                crop[y0 : y1 + 1, x0 : x1 + 1] = True
                                candidates.append(("bbox", np.logical_and(base_mask, crop)))

                    area_prior = float(np.count_nonzero(prior_mask)) if (prior_mask is not None) else 0.0
                    score_area_w = float(getattr(fusion, "score_area_weight", 0.12))
                    neg_w = float(getattr(fusion, "neg_leak_weight", 0.5))
                    change_w = float(getattr(fusion, "score_change_weight", 0.05))

                    def _score(m: np.ndarray) -> float:
                        s_pos = float(compute_point_support(m, inlier_pts))
                        s_neg = float(compute_point_support(m, neg_pts_t)) if neg_pts_t.size else 0.0
                        s = float(s_pos) - float(neg_w) * float(s_neg)
                        area_ref = area_prior if (area_prior > 0.0) else float(np.count_nonzero(base_mask))
                        if area_ref > 0.0:
                            area = float(np.count_nonzero(m))
                            ratio = (area + 1e-6) / (area_ref + 1e-6)
                            area_pen = float(abs(np.log(ratio)))
                            s = float(s) - float(score_area_w) * float(area_pen)
                        iou_base = float(compute_mask_iou(m, base_mask))
                        s = float(s) - float(change_w) * float(1.0 - iou_base)
                        return float(s)

                    best_name = "base"
                    best_mask = base_mask
                    best_score = _score(base_mask)
                    switch_margin = float(getattr(fusion, "score_switch_margin", 0.02))
                    for name, m in candidates[1:]:
                        sc = _score(m)
                        if sc > best_score + switch_margin:
                            best_score = sc
                            best_name = str(name)
                            best_mask = m

                    fused = best_mask.astype(bool)
                    fused_source = best_name

            # Optional bbox crop: if SAM2 mask is much larger than the point bbox, it
            # often indicates leakage into background. Cropping is a conservative way
            # to remove far-away false positives without needing GT.
            if (
                bool(getattr(fusion, "enable_point_bbox_crop", False))
                and points_reliable
                and inlier_pts.size
                and fused.any()
            ):
                box_xyxy = _box_from_points(
                    np.asarray(inlier_pts, dtype=np.float32),
                    pad=int(getattr(fusion, "point_bbox_pad", 10)),
                    hw=(h, w),
                )
                x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy.tolist()]
                x0 = int(np.clip(x0, 0, max(0, w - 1)))
                y0 = int(np.clip(y0, 0, max(0, h - 1)))
                x1 = int(np.clip(x1, 0, max(0, w - 1)))
                y1 = int(np.clip(y1, 0, max(0, h - 1)))
                if x1 > x0 and y1 > y0:
                    bbox_area = float((x1 - x0 + 1) * (y1 - y0 + 1))
                    mask_area = float(np.count_nonzero(fused))
                    if bbox_area > 0.0 and (mask_area / bbox_area) > float(getattr(fusion, "bbox_crop_ratio_thr", 1.3)):
                        crop = np.zeros_like(fused, dtype=bool)
                        crop[y0 : y1 + 1, x0 : x1 + 1] = True
                        fused = np.logical_and(fused, crop)

            if (
                bool(getattr(fusion, "enable_point_dist_gate", False))
                and points_reliable
                and inlier_pts.size
                and fused.any()
            ):
                gate = point_distance_gate((h, w), inlier_pts, thr_px=float(getattr(fusion, "point_dist_thr_px", 25.0)))
                fused = np.logical_and(fused, gate)

            # Optional per-frame refinement with SAM2 image predictor driven by point tracks.
            img_refined = False
            if (
                bool(getattr(fusion, "enable_image_refine", False))
                and points_reliable
                and inlier_pts.size
                and (int(ti) % int(max(1, getattr(fusion, "image_refine_every", 1))) == 0)
            ):
                try:
                    img_mask = self._reseed_mask(
                        frame_rgb_uint8=frames_rgb_uint8[ti],
                        points_xy=inlier_pts,
                        hw=(h, w),
                    )
                    support_base = compute_point_support(fused, inlier_pts)
                    support_img = compute_point_support(img_mask, inlier_pts)
                    area_base = float(np.count_nonzero(fused))
                    area_img = float(np.count_nonzero(img_mask))

                    support_gain = float(getattr(fusion, "image_refine_support_gain", 0.05))
                    support_drop_tol = float(getattr(fusion, "image_refine_support_drop_tol", 0.02))
                    area_ratio = float(getattr(fusion, "image_refine_area_ratio", 0.95))

                    use_img = False
                    if support_img >= support_base + support_gain:
                        use_img = True
                    elif support_img >= support_base - support_drop_tol and area_img <= area_base * area_ratio:
                        use_img = True

                    if use_img:
                        fused = img_mask
                        img_refined = True
                except Exception:
                    img_refined = False

            fused = postprocess_mask(
                fused,
                close_ks=int(fusion.close_ks),
                open_ks=int(fusion.open_ks),
                min_area=int(fusion.min_area),
            )

            support = compute_point_support(fused, inlier_pts) if (points_reliable and inlier_pts.size) else 0.0
            support_sam2_work = compute_point_support(base_mask, inlier_pts) if (points_reliable and inlier_pts.size) else 0.0
            support_sam2_raw = compute_point_support(raw_mask, inlier_pts) if (points_reliable and inlier_pts.size) else 0.0

            refined = False
            if (
                bool(fusion.enable_reseed)
                and points_reliable
                and inlier_pts.size
                and (support < float(fusion.support_thr))
                and (cooldown <= 0)
                and (num_refines < int(fusion.max_refines))
            ):
                try:
                    reseed_mask = self._reseed_mask(
                        frame_rgb_uint8=frames_rgb_uint8[ti],
                        points_xy=inlier_pts,
                        hw=(h, w),
                    )
                    reseed_support = compute_point_support(reseed_mask, inlier_pts)
                except Exception:
                    reseed_mask = None
                    reseed_support = support

                if reseed_mask is not None and float(reseed_support) > float(support):
                    refined = True
                    num_refines += 1
                    cooldown = int(fusion.cooldown_frames)
                    support_before = float(support)
                    fused = reseed_mask
                    support = float(reseed_support)

                    refine_events.append(
                        {
                            "frame_idx": int(ti),
                            "support_before": float(support_before),
                            "support_sam2_raw": float(support_sam2_raw),
                            "support_sam2_work": float(support_sam2_work),
                            "support_after": float(support),
                            "n_inliers": int(n_inliers),
                        }
                    )

                    # Update SAM2 state + re-propagate baseline from this frame forward.
                    self.sam2.add_new_mask(state=state, frame_idx=int(ti), obj_id=1, mask_bool=fused)
                    for fj, obj_ids, mask_logits in self.sam2.propagate_in_video(state=state, start_frame_idx=int(ti)):
                        fj_i = int(fj)
                        if fj_i >= t:
                            break
                        try:
                            obj_i = list(obj_ids).index(1)
                        except ValueError:
                            continue
                        masks_sam2_work[fj_i] = (mask_logits[obj_i] > 0.0).detach().cpu().numpy().astype(bool)

            masks_joint[ti] = fused
            if cooldown > 0 and not refined:
                cooldown -= 1

            if neg_pts_t.size:
                neg_leak_joint = float(compute_point_support(fused, neg_pts_t))
                n_neg_vis = int(neg_pts_t.shape[0])
            else:
                neg_leak_joint = 0.0
                n_neg_vis = 0

            support_stats.append(
                {
                    "frame_idx": int(ti),
                    "points_reliable": bool(points_reliable),
                    "n_visible": int(n_vis),
                    "n_inliers": int(n_inliers),
                    "n_neg_visible": int(n_neg_vis),
                    "support_sam2_raw": float(support_sam2_raw),
                    "support_sam2_work": float(support_sam2_work),
                    "support_joint": float(support),
                    "support_base": float(support_base),
                    "support_prior": float(support_prior),
                    "prior_source": (None if prior_source is None else str(prior_source)),
                    "area_ratio": (None if area_ratio is None else float(area_ratio)),
                    "neg_leak_base": float(neg_leak_base),
                    "neg_leak_joint": float(neg_leak_joint),
                    "leak": bool(leak),
                    "miss": bool(miss),
                    "fused_source": str(fused_source),
                    "refined": bool(refined),
                    "img_refined": bool(img_refined),
                }
            )

        return Samv2JointOutputs(
            masks_baseline=masks_sam2_raw,
            masks_joint=masks_joint,
            queries_txy=queries_np,
            tracks_xy=tracks_xy,
            vis_scores=vis_np,
            num_pos_points=int(n_pos),
            num_neg_points=int(n_neg),
            support_stats=support_stats,
            refine_events=refine_events,
        )
