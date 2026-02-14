"""Utilities to normalize dataset outputs for the unified training pipeline.

Historically different datasets in this codebase returned slightly different
schemas (tensor vs numpy, `visibles` vs `valids`, etc.). The unified datamodule
wraps datasets and calls :func:`unified_matching_tracking_dataset` to ensure a
consistent, training-friendly output format.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch


def _to_tensor(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        # Use as_tensor to avoid an extra copy when possible.
        return torch.as_tensor(value)
    return value


def _squeeze_last_dim_if_one(x: torch.Tensor) -> torch.Tensor:
    # Only squeeze when the last dim is a trailing singleton (e.g. [T, N, 1]).
    # Avoid collapsing point dimension when N==1 (e.g. [T, 1]).
    if x.dim() >= 3 and x.shape[-1] == 1:
        return x.squeeze(-1)
    return x


def unified_matching_tracking_dataset(raw_data: Any, config: Any | None = None) -> Dict[str, Any]:
    """Convert a dataset sample into the canonical unified schema.

    Expected (tracking) keys after normalization:
    - images: float tensor, shape [T, C, H, W]
    - trajs: float tensor, shape [T, N, 2] (x, y)
    - visibles: bool tensor, shape [T, N]
    - valids: bool tensor, shape [T, N] (defaults to visibles if missing)
    - occs: bool tensor, shape [T, N] (defaults to ~valids if missing)

    For matching datasets, some of these fields may be absent. In that case,
    downstream code must provide supervision (e.g. via depth-based warping).
    """
    gt_scale = 8
    if config is not None and hasattr(config, "get"):
        try:
            gt_scale = int(config.get("gt_scale", gt_scale))
        except Exception:
            gt_scale = 8

    if not isinstance(raw_data, dict):
        raise TypeError(f"Expected dataset sample to be dict-like, got: {type(raw_data)!r}")

    data: Dict[str, Any] = {k: _to_tensor(v) for k, v in raw_data.items()}

    # Unify naming: many datasets use `visibles` only.
    if "valids" not in data and "visibles" in data:
        data["valids"] = data["visibles"]

    # Convert vis/valid/occ tensors to bool and remove trailing singleton dims.
    for key in ("visibles", "valids", "occs"):
        if key not in data:
            continue
        v = data[key]
        if isinstance(v, torch.Tensor):
            v = _squeeze_last_dim_if_one(v)
            if v.dtype != torch.bool:
                v = v > 0
            data[key] = v

    # Default occs from valids if missing.
    if "occs" not in data and "valids" in data and isinstance(data["valids"], torch.Tensor):
        data["occs"] = ~data["valids"]

    # Build coarse-class supervision for video-style datasets when missing.
    #
    # The causal video training path expects `gt_cls_ids_S` / `gt_cls_ids_vis_S` to exist
    # for any batch that goes through `ReTrackerLoss.causal_video_forward`. Some datasets
    # (e.g. PointOdyssey) provide trajectories + valids but not the coarse token IDs.
    if (
        "images" in data
        and "trajs" in data
        and "valids" in data
        and "gt_cls_ids_S" not in data
        and isinstance(data["images"], torch.Tensor)
        and isinstance(data["trajs"], torch.Tensor)
        and isinstance(data["valids"], torch.Tensor)
    ):
        images = data["images"]
        trajs = data["trajs"]
        valids = data["valids"]

        if images.dim() == 5 and trajs.dim() == 4 and valids.dim() == 3:
            h, w = int(images.shape[-2]), int(images.shape[-1])
            h8 = max(1, int(h // gt_scale))
            w8 = max(1, int(w // gt_scale))
            last_cls = int(h8 * w8)

            trajs_xy = trajs if trajs.dtype == torch.float32 else trajs.to(dtype=torch.float32)
            div = float(gt_scale)
            half = float(gt_scale) / 2.0

            x_c = torch.div(trajs_xy[..., 0] + half, div, rounding_mode="trunc").to(torch.long)
            y_c = torch.div(trajs_xy[..., 1] + half, div, rounding_mode="trunc").to(torch.long)
            x_c.clamp_(0, w8 - 1)
            y_c.clamp_(0, h8 - 1)

            gt_cls_ids_S = (y_c * w8 + x_c).to(torch.long)
            valids_bool = valids if valids.dtype == torch.bool else valids > 0
            gt_cls_ids_S = gt_cls_ids_S.clone()
            gt_cls_ids_S[~valids_bool] = last_cls

            data["gt_cls_ids_S"] = gt_cls_ids_S
            data["gt_cls_ids_vis_S"] = valids_bool

        elif images.dim() == 4 and trajs.dim() == 3 and valids.dim() == 2:
            h, w = int(images.shape[-2]), int(images.shape[-1])
            h8 = max(1, int(h // gt_scale))
            w8 = max(1, int(w // gt_scale))
            last_cls = int(h8 * w8)

            trajs_xy = trajs if trajs.dtype == torch.float32 else trajs.to(dtype=torch.float32)
            div = float(gt_scale)
            half = float(gt_scale) / 2.0

            x_c = torch.div(trajs_xy[..., 0] + half, div, rounding_mode="trunc").to(torch.long)
            y_c = torch.div(trajs_xy[..., 1] + half, div, rounding_mode="trunc").to(torch.long)
            x_c.clamp_(0, w8 - 1)
            y_c.clamp_(0, h8 - 1)

            gt_cls_ids_S = (y_c * w8 + x_c).to(torch.long)
            valids_bool = valids if valids.dtype == torch.bool else valids > 0
            gt_cls_ids_S = gt_cls_ids_S.clone()
            gt_cls_ids_S[~valids_bool] = last_cls

            data["gt_cls_ids_S"] = gt_cls_ids_S
            data["gt_cls_ids_vis_S"] = valids_bool

    # NOTE: For matching datasets we intentionally do NOT materialize `images`
    # from `image0`/`image1` here.
    #
    # Creating both `image0/image1` *and* `images` duplicates memory and can
    # significantly increase host->device transfer cost. The model preprocessing
    # step (`retracker.models.utils.model_utils._preprocess_data`) will stack
    # images when needed.

    # Common fallbacks for metadata keys (used for logging).
    if "scene_name" not in data:
        if "scene_id" in data:
            data["scene_name"] = data["scene_id"]
        elif "images_path" in data:
            data["scene_name"] = data["images_path"]
        else:
            data["scene_name"] = "unknown"
    if "dataset_name" not in data:
        data["dataset_name"] = "unknown"

    return data


__all__ = ["unified_matching_tracking_dataset"]
