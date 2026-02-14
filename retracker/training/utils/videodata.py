"""Training-time helpers for turning sequence batches into pairs/triplets.

These helpers are used by the Lightning training stack to convert a batch of
video data into the dict format expected by the model forward.

They intentionally live under `retracker.training.utils` (not `retracker.utils`)
because they are not needed for inference-only usage.
"""

from __future__ import annotations

from typing import Any, Dict, List

import os
import torch


def construct_pairs(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Construct pairwise samples from a batched video sequence.

    Expected batch keys (subset):
    - images: Tensor with shape (B, F, C, H, W)
    - occs, trajs, visibles, valids: tensors with matching frame dimension.

    Returns a list of dicts, each representing (image0, image1) pairs.
    """
    pairs: List[Dict[str, Any]] = []
    frame_count = batch["images"].shape[1]

    if os.getenv("RETRACKER_DEBUG_OOB", "0") == "1":
        def _shape(x: Any) -> str:
            if isinstance(x, torch.Tensor):
                return f"{tuple(x.shape)} {x.dtype} {x.device}"
            return "None"

        print(
            "[DBG:construct_pairs] "
            f"images={_shape(batch.get('images'))} "
            f"trajs={_shape(batch.get('trajs'))} "
            f"valids={_shape(batch.get('valids'))} "
            f"visibles={_shape(batch.get('visibles'))} "
            f"occs={_shape(batch.get('occs'))} "
            f"frame_count={frame_count}"
        )

    def _align_temporal(x: Any, name: str) -> Any:
        if not isinstance(x, torch.Tensor):
            return x

        if x.dim() == 1:
            if os.getenv("RETRACKER_DEBUG_OOB", "0") == "1":
                print(f"[DBG:align_temporal] {name} dim=1 shape={tuple(x.shape)}")
            return x

        # Infer missing batch dimension when possible.
        if x.dim() >= 2 and x.shape[0] == frame_count:
            x = x.unsqueeze(0)
        elif x.dim() == 2:
            # (F, N) or (N, F) -> add batch dim and fix time axis below.
            x = x.unsqueeze(0)
        elif x.dim() == 3 and x.shape[1] != frame_count and x.shape[0] != frame_count:
            # Ambiguous shape, add batch dim to keep indexing safe.
            x = x.unsqueeze(0)

        if x.dim() < 2:
            return x

        time_dims = [idx for idx in range(1, x.dim()) if x.shape[idx] == frame_count]
        if time_dims:
            time_dim = 1 if 1 in time_dims else time_dims[0]
            if time_dim != 1:
                perm = list(range(x.dim()))
                perm.pop(time_dim)
                perm.insert(1, time_dim)
                x = x.permute(*perm)
        else:
            if os.getenv("RETRACKER_DEBUG_OOB", "0") == "1":
                print(
                    f"[DBG:align_temporal] {name} no_time_dim "
                    f"shape={tuple(x.shape)} frame_count={frame_count}"
                )
            return x

        if x.shape[1] < frame_count:
            pad_len = frame_count - x.shape[1]
            pad = x[:, -1:].repeat([1, pad_len] + [1] * (x.dim() - 2))
            x = torch.cat([x, pad], dim=1)
        elif x.shape[1] > frame_count:
            x = x[:, :frame_count]

        if os.getenv("RETRACKER_DEBUG_OOB", "0") == "1":
            print(f"[DBG:align_temporal] {name} -> {tuple(x.shape)} (frame_count={frame_count})")

        return x

    batch = dict(batch)
    batch["trajs"] = _align_temporal(batch.get("trajs"), "trajs")
    batch["occs"] = _align_temporal(batch.get("occs"), "occs")
    batch["visibles"] = _align_temporal(batch.get("visibles"), "visibles")
    batch["valids"] = _align_temporal(batch.get("valids"), "valids")

    # (0,0,1) to (0,6,7)
    for idx in range(1, frame_count):
        pairs.append(
            {
                "image0": batch["images"][:, 0],
                "image1": batch["images"][:, idx],
                "occs": batch["occs"][:, [0, idx]],
                "trajs": batch["trajs"][:, [0, idx]],
                "visibles": batch["visibles"][:, [0, idx]],
                "valids": batch["valids"][:, [0, idx]],
                "frame_idx": idx,
                "frame_num": frame_count,
                "is_first_frame": idx == 1,
                "is_last_frame": idx == frame_count - 1,
                "dataset_name": batch["dataset_name"],
                "scene_name": batch["scene_name"],
            }
        )
    return pairs


def construct_triplets(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Construct triplet samples from an (unbatched) video sequence.

    Note: This helper preserves the legacy behavior where the frame dimension
    is expected at dim=0 (i.e. (F, C, H, W) rather than (B, F, ...)).
    """
    triplets: List[Dict[str, Any]] = []
    frame_count = batch["images"].shape[0]

    # (0,0,1) to (0,6,7)
    for idx in range(frame_count - 1):
        triplets.append(
            {
                "scale": batch["scale"],
                "image0": batch["images"][0],
                "image_m": batch["images"][max(idx, 0)],
                "image1": batch["images"][idx + 1],
                "occs": batch["occs"][[0, idx, idx + 1]],
                "trajs": batch["trajs"][[0, idx, idx + 1]],
                "visibles": batch["visibles"][[0, idx, idx + 1]],
                "valids": batch["valids"][[0, idx, idx + 1]],
                "frame_idx": idx + 1,
                "frame_num": frame_count,
                "is_first_frame": idx + 1 == 1,
                "is_last_frame": idx + 1 == frame_count - 1,
                "dataset_name": batch["dataset_name"],
                "scene_name": batch["scene_name"],
            }
        )
    return triplets


def construct_triplets_in_one_forward(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Construct triplets from a batched video sequence (B, F, ...)."""
    triplets: List[Dict[str, Any]] = []
    frame_count = batch["images"].shape[1]

    # (0,0,1) to (0,6,7)
    for idx in range(frame_count - 1):
        triplets.append(
            {
                "scale": batch["scale"],
                "image0": batch["images"][:, 0],
                "image_m": batch["images"][:, max(idx, 0)],
                "image1": batch["images"][:, idx + 1],
                "occs": batch["occs"][:, [0, idx, idx + 1]],
                "trajs": batch["trajs"][:, [0, idx, idx + 1]],
                "visibles": batch["visibles"][:, [0, idx, idx + 1]],
                "valids": batch["valids"][:, [0, idx, idx + 1]],
                # Preserve legacy tensor-valued flags.
                "frame_idx": torch.Tensor([idx + 1]),
                "frame_num": torch.Tensor([frame_count]),
                "is_first_frame": torch.Tensor([idx + 1]) == 1,
                "is_last_frame": torch.Tensor([idx + 1]) == frame_count - 1,
                "dataset_name": batch["dataset_name"],
                "scene_name": batch["scene_name"],
            }
        )
    return triplets


def cache_video_data(cache_list: List[Dict[str, Any]], frame_data: Dict[str, Any]) -> None:
    """Append a single-frame slice into a rolling cache used by some trainers."""
    extracted_data = {
        "images": frame_data["image1"],
        # 0,1,2
        "occs": frame_data["occs"][:, -1],
        "trajs": frame_data["trajs"][:, -1],
        "visibles": frame_data["visibles"][:, -1],
        "valids": frame_data["valids"][:, -1],
    }
    cache_list.append(extracted_data)
