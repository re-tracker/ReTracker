"""MegaDepth multi-view dataset for joint coarse-to-fine training.

This dataset samples one anchor image and multiple target images from the same
MegaDepth scene (based on `pair_infos`). It returns tracking-style tensors:

- images:   [T, C, H, W]
- trajs:    [T, N, 2]  (x, y) in resized/padded image coordinates
- valids:   [T, N]
- visibles: [T, N]
- occs:     [T, N]
- gt_cls_ids_S / gt_cls_ids_vis_S: coarse supervision at `gt_scale` (default: 8)

Design notes:
- This is intended as an *optional* training alternative to pairwise matching.
- It intentionally does NOT return `image0` / `image1` so the unified dataloader
  routes it through the video/tracking training path.
"""

from __future__ import annotations

import os.path as osp
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from retracker.data.datasets.io import read_megadepth_depth, read_megadepth_gray
from retracker.training.geometry import warp_kpts
from retracker.utils.rich_utils import CONSOLE


class MegaDepthMultiViewDataset(Dataset):
    """One MegaDepth scene (.npz with pair_infos) -> multi-view training samples."""

    def __init__(
        self,
        root_dir: str,
        npz_path: str,
        mode: str = "train",
        min_overlap_score: float = 0.4,
        img_resize: Optional[list[int]] = None,
        df: Optional[int] = None,
        img_padding: bool = False,
        augment_fn=None,
        fp16: bool = False,
        read_gray: bool = True,
        read_depth: bool = True,
        num_frames: int = 12,
        num_points: int = 160,
        gt_scale: int = 8,
        invalid_coord: float = -1e4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.root_dir = str(root_dir)
        self.mode = str(mode)
        self.scene_id = osp.basename(npz_path).split(".")[0]

        self.img_resize = img_resize
        self.df = df
        self.img_padding = bool(img_padding)
        self.augment_fn = augment_fn if self.mode == "train" else None

        self.fp16 = bool(fp16)
        self.read_gray = bool(read_gray)
        self.read_depth = bool(read_depth)

        self.num_frames = int(num_frames)
        if self.num_frames <= 1:
            raise ValueError("num_frames must be > 1")
        self.num_points = int(num_points)
        if self.num_points <= 0:
            raise ValueError("num_points must be > 0")

        self.gt_scale = int(gt_scale)
        if self.gt_scale <= 0:
            raise ValueError("gt_scale must be > 0")

        self.invalid_coord = float(invalid_coord)
        self.seed = int(seed)

        if self.mode == "train":
            if self.img_resize is None or not self.img_padding:
                raise ValueError("Training MegaDepthMultiView requires img_resize + img_padding")

        if self.mode == "test" and min_overlap_score > 0:
            CONSOLE.print("[yellow]min_overlap_score!=0 in test mode; forcing to 0[/yellow]")
            min_overlap_score = -3.0

        scene_info_obj = np.load(npz_path, allow_pickle=True)
        if isinstance(scene_info_obj, dict):
            scene_info = scene_info_obj
        else:
            scene_info = {k: scene_info_obj[k] for k in scene_info_obj.files}
            try:
                scene_info_obj.close()
            except Exception:
                pass

        pair_infos = scene_info["pair_infos"].copy()
        self.scene_info = {k: scene_info[k] for k in scene_info.keys() if k != "pair_infos"}

        # Keep only strong-overlap pairs.
        self.pair_infos: List[Any] = [pi for pi in pair_infos if float(pi[1]) > float(min_overlap_score)]

        self.dataset_name = self._normalize_dataset_name(
            self.scene_info.get("dataset_name", "megadepth")
        )

        # ---- Cached / precomputed per-image metadata ----
        image_rel = [self._normalize_rel_path(rel) for rel in list(self.scene_info["image_paths"])]
        depth_rel = [self._normalize_rel_path(rel) for rel in list(self.scene_info["depth_paths"])]

        self._image_paths_default: list[str | None] = [
            self._join_dataset_rel(rel) for rel in image_rel
        ]
        self._image_paths_resolved: list[str | None] = [None] * len(self._image_paths_default)

        self._depth_paths: list[str | None] = [self._join_dataset_rel(rel) for rel in depth_rel]

        intrinsics_np, intrinsics_valid = self._to_float_matrix_array(
            self.scene_info["intrinsics"],
            matrix_shape=(3, 3),
            field_name="intrinsics",
        )
        self._intrinsics = torch.from_numpy(intrinsics_np)
        self._intrinsics_valid = intrinsics_valid

        poses_np, poses_valid = self._to_float_matrix_array(
            self.scene_info["poses"],
            matrix_shape=(4, 4),
            field_name="poses",
        )
        self._poses_np = poses_np
        self._poses_valid = poses_valid.copy()

        self._poses_inv_np = np.repeat(np.eye(4, dtype=np.float32)[None], poses_np.shape[0], axis=0)
        for pose_index in np.where(self._poses_valid)[0].tolist():
            try:
                self._poses_inv_np[pose_index] = np.linalg.inv(poses_np[pose_index])
            except np.linalg.LinAlgError:
                self._poses_valid[pose_index] = False

        # Build an undirected adjacency list so any view can be the anchor.
        valid_pair_infos: list[Any] = []
        dropped_invalid_pairs = 0
        adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for pi in self.pair_infos:
            if len(pi) == 3:
                (idx0, idx1), overlap_score, _ = pi
            elif len(pi) == 2:
                (idx0, idx1), overlap_score = pi
            else:
                raise ValueError("Unsupported pair_info format")

            i0, i1 = int(idx0), int(idx1)
            if not self._pair_has_required_paths(i0, i1):
                dropped_invalid_pairs += 1
                continue

            score = float(overlap_score)
            valid_pair_infos.append(pi)
            adjacency[i0].append((i1, score))
            adjacency[i1].append((i0, score))

        self.pair_infos = valid_pair_infos
        if dropped_invalid_pairs > 0:
            CONSOLE.print(
                f"[yellow][MegaDepthMultiView] Scene '{self.scene_id}' dropped "
                f"{dropped_invalid_pairs} pair(s) with invalid image/depth paths.[/yellow]"
            )

        # Allow anchors even when they don't have enough direct neighbors for the requested
        # `num_frames`. We will fall back to sampling with replacement in that case. This
        # keeps the dataset usable for small debug splits / rare scenes.
        self._anchors: list[int] = sorted([k for k, v in adjacency.items() if len(v) > 0])
        self._adjacency = adjacency
        self._neighbor_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for anchor, neighbors in adjacency.items():
            if not neighbors:
                continue
            cand_ids = np.array([n[0] for n in neighbors], dtype=np.int64)
            cand_scores = np.array([max(float(n[1]), 1e-6) for n in neighbors], dtype=np.float64)
            prob = cand_scores / cand_scores.sum()
            self._neighbor_cache[int(anchor)] = (cand_ids, prob)

        if not self._anchors:
            # Keep dataset init non-fatal; builders can skip empty scenes if desired.
            CONSOLE.print(
                f"[yellow][MegaDepthMultiView] Scene '{self.scene_id}' has no anchors "
                f"with any neighbors after filtering (pairs={len(self.pair_infos)}).[/yellow]"
            )

    def __len__(self) -> int:
        # Provide enough indices to sample different target sets for the same anchor.
        if not self._anchors:
            return 0
        return max(1, max(len(self.pair_infos), len(self._anchors)))

    @staticmethod
    def _normalize_rel_path(rel: Any) -> str | None:
        if rel is None:
            return None
        if isinstance(rel, bytes):
            rel = rel.decode("utf-8", errors="ignore")
        rel_str = str(rel).strip()
        if not rel_str or rel_str.lower() in {"none", "nan"}:
            return None
        return rel_str

    @classmethod
    def _normalize_dataset_name(cls, dataset_name: Any) -> str:
        normalized = cls._normalize_rel_path(dataset_name)
        if normalized is None:
            return "megadepth"
        return normalized

    def _join_dataset_rel(self, rel: str | None) -> str | None:
        if rel is None:
            return None
        return osp.join(self.root_dir, self.dataset_name, rel)

    @staticmethod
    def _reshape_matrix_array(
        array: np.ndarray,
        matrix_shape: tuple[int, int],
        field_name: str,
    ) -> np.ndarray:
        matrix_size = int(np.prod(matrix_shape))

        if array.ndim >= 2 and tuple(array.shape[-2:]) == matrix_shape:
            return array.reshape(-1, matrix_shape[0], matrix_shape[1])

        if array.ndim == 2 and int(array.shape[-1]) == matrix_size:
            return array.reshape(-1, matrix_shape[0], matrix_shape[1])

        if array.ndim == 1 and int(array.shape[0]) == matrix_size:
            return array.reshape(1, matrix_shape[0], matrix_shape[1])

        raise TypeError(
            f"MegaDepthMultiView scene metadata field '{field_name}' has unsupported shape "
            f"{tuple(array.shape)}; expected trailing shape {matrix_shape}"
        )

    @classmethod
    def _to_float_matrix_array(
        cls,
        values: Any,
        matrix_shape: tuple[int, int],
        field_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(values)

        if raw.dtype != np.object_:
            numeric = raw.astype(np.float32, copy=False)
            matrices = cls._reshape_matrix_array(numeric, matrix_shape, field_name)
            valid_mask = np.isfinite(matrices).all(axis=(1, 2))
            return matrices, valid_mask

        try:
            numeric = raw.astype(np.float32)
            matrices = cls._reshape_matrix_array(numeric, matrix_shape, field_name)
            valid_mask = np.isfinite(matrices).all(axis=(1, 2))
            return matrices, valid_mask
        except Exception:
            pass

        if raw.ndim == 0:
            iterable = [raw.item()]
        else:
            iterable = list(raw)

        rows: list[np.ndarray] = []
        valid_entries: list[bool] = []

        def _invalid_placeholder() -> np.ndarray:
            if matrix_shape[0] == matrix_shape[1]:
                return np.eye(matrix_shape[0], dtype=np.float32)
            return np.zeros(matrix_shape, dtype=np.float32)

        for item in iterable:
            if item is None:
                rows.append(_invalid_placeholder())
                valid_entries.append(False)
                continue

            try:
                arr = np.asarray(item, dtype=np.float32)
                arr = cls._reshape_matrix_array(arr, matrix_shape, field_name)
                if arr.shape[0] != 1:
                    raise TypeError(
                        f"MegaDepthMultiView scene metadata field '{field_name}' item has shape "
                        f"{tuple(arr.shape)}; expected single matrix {matrix_shape}"
                    )
                mat = arr[0]
                is_valid = bool(np.isfinite(mat).all())
                rows.append(mat if is_valid else _invalid_placeholder())
                valid_entries.append(is_valid)
            except Exception:
                rows.append(_invalid_placeholder())
                valid_entries.append(False)

        matrices = np.stack(rows, axis=0).astype(np.float32, copy=False)
        return matrices, np.asarray(valid_entries, dtype=bool)

    def _index_has_required_paths(self, idx: int) -> bool:
        n_images = len(self._image_paths_default)
        if idx < 0 or idx >= n_images:
            return False

        if self._image_paths_default[idx] is None:
            return False

        n_depths = len(self._depth_paths)
        if idx < 0 or idx >= n_depths:
            return False

        if self._depth_paths[idx] is None:
            return False

        if idx >= int(self._intrinsics.shape[0]):
            return False

        if not bool(self._intrinsics_valid[idx]):
            return False

        if idx >= int(self._poses_np.shape[0]):
            return False

        if not bool(self._poses_valid[idx]):
            return False

        return True

    def _pair_has_required_paths(self, idx0: int, idx1: int) -> bool:
        return self._index_has_required_paths(int(idx0)) and self._index_has_required_paths(int(idx1))

    def _resolve_image_path(self, idx: int) -> str:
        cached = self._image_paths_resolved[idx]
        if cached is not None:
            return cached

        img_path = self._image_paths_default[idx]
        if img_path is None:
            raise RuntimeError(
                f"MegaDepthMultiView scene {self.scene_id}: image_paths[{idx}] is None/invalid"
            )
        if osp.exists(img_path):
            self._image_paths_resolved[idx] = img_path
            return img_path

        base = osp.basename(img_path)
        depth_abs = self._depth_paths[idx]
        if depth_abs is None:
            self._image_paths_resolved[idx] = img_path
            return img_path
        base_path = depth_abs.split("/depths/")[0]
        resolved = osp.join(base_path, "imgs", base)
        self._image_paths_resolved[idx] = resolved
        return resolved

    def _resolve_depth_path(self, idx: int) -> str:
        depth_path = self._depth_paths[idx]
        if depth_path is None:
            raise RuntimeError(
                f"MegaDepthMultiView scene {self.scene_id}: depth_paths[{idx}] is None/invalid"
            )
        return depth_path

    def _sample_anchor_and_targets(self, index: int) -> Tuple[int, list[int]]:
        if not self._anchors:
            raise IndexError("Empty MegaDepthMultiViewDataset (no anchors available)")

        anchor = self._anchors[int(index) % len(self._anchors)]
        cand = self._neighbor_cache.get(anchor)
        if cand is None:
            raise RuntimeError(f"Missing neighbor cache for anchor={anchor}")
        cand_ids, prob = cand

        rng = np.random.default_rng(self.seed + int(index))
        num_targets = self.num_frames - 1
        replace = bool(cand_ids.shape[0] < num_targets)
        chosen = rng.choice(cand_ids, size=num_targets, replace=replace, p=prob).tolist()
        return anchor, [int(x) for x in chosen]

    def _sample_queries(self, mask0: Optional[torch.Tensor], h: int, w: int, index: int) -> torch.Tensor:
        gen = torch.Generator()
        gen.manual_seed(self.seed + int(index))

        if mask0 is not None:
            flat = mask0.reshape(-1).to(torch.float32)
            # Avoid all-zero probabilities in pathological cases.
            flat = flat + 1e-6
            idxs = torch.multinomial(flat, num_samples=self.num_points, replacement=True, generator=gen)
            ys = (idxs // w).to(torch.float32)
            xs = (idxs % w).to(torch.float32)
            return torch.stack([xs, ys], dim=-1)

        xs = torch.randint(0, w, (self.num_points,), generator=gen, dtype=torch.int64).to(torch.float32)
        ys = torch.randint(0, h, (self.num_points,), generator=gen, dtype=torch.int64).to(torch.float32)
        return torch.stack([xs, ys], dim=-1)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        anchor_idx, target_idxs = self._sample_anchor_and_targets(index)
        frame_idxs = [anchor_idx] + list(target_idxs)

        images: list[torch.Tensor] = []
        masks: list[Optional[torch.Tensor]] = []
        scales: list[torch.Tensor] = []
        depths: list[torch.Tensor] = []
        Ks: list[torch.Tensor] = []
        poses: list[np.ndarray] = []

        for idx in frame_idxs:
            img_path = self._resolve_image_path(idx)
            image, mask, scale, _origin_size = read_megadepth_gray(
                img_path,
                resize=self.img_resize,
                df=self.df,
                padding=self.img_padding,
                augment_fn=self.augment_fn,
                read_gray=self.read_gray,
            )

            if self.fp16:
                image = image.half()

            images.append(image)
            masks.append(mask)
            scales.append(scale)

            Ks.append(self._intrinsics[idx])
            poses.append(self._poses_np[idx])

            if self.read_depth:
                depth_path = self._resolve_depth_path(idx)
                depth = read_megadepth_depth(depth_path, pad_to=None)
                if self.fp16:
                    depth = depth.half()
                depths.append(depth)

        if not self.read_depth:
            raise ValueError("MegaDepthMultiViewDataset requires read_depth=True for warping supervision")

        # Stack images to [T, C, H, W]
        images_t = torch.stack(images, dim=0)
        t, _c, h, w = images_t.shape

        # Sample anchor queries in resized coord space.
        queries = self._sample_queries(masks[0], h=h, w=w, index=index)  # [N, 2] in resized coords

        trajs = torch.full((t, self.num_points, 2), self.invalid_coord, dtype=torch.float32)
        valids = torch.zeros((t, self.num_points), dtype=torch.bool)
        visibles = torch.zeros((t, self.num_points), dtype=torch.bool)

        trajs[0] = queries
        valids[0] = True
        visibles[0] = True

        scale0 = scales[0].to(torch.float32)  # [w_orig/w_resized, h_orig/h_resized]
        q_orig = queries * scale0[None, :]

        depth0 = depths[0].to(torch.float32)
        K0 = Ks[0].to(torch.float32)
        T0_inv = self._poses_inv_np[anchor_idx]

        for frame_i in range(1, t):
            depth1 = depths[frame_i].to(torch.float32)
            K1 = Ks[frame_i].to(torch.float32)
            T1 = poses[frame_i]

            T_0to1 = torch.from_numpy(T1 @ T0_inv).to(torch.float32)

            valid_mask, w_q_orig = warp_kpts(
                q_orig[None],
                depth0[None],
                depth1[None],
                T_0to1[None],
                K0[None],
                K1[None],
            )

            valid_mask = valid_mask[0]
            w_q_orig = w_q_orig[0]

            scale1 = scales[frame_i].to(torch.float32)
            w_q_resized = w_q_orig / scale1[None, :]

            invalid_xy = torch.full_like(w_q_resized, self.invalid_coord)
            w_q_resized = torch.where(valid_mask[:, None], w_q_resized, invalid_xy)

            trajs[frame_i] = w_q_resized
            valids[frame_i] = valid_mask
            visibles[frame_i] = valid_mask

        occs = ~valids

        # Coarse class supervision at `gt_scale` (default 8 -> 64x64 for 512x512 crops).
        h8 = int(h // self.gt_scale)
        w8 = int(w // self.gt_scale)
        last_cls = h8 * w8

        trajs_xy = trajs.clone()
        x_c = torch.floor((trajs_xy[..., 0] + self.gt_scale / 2.0) / float(self.gt_scale)).to(torch.long)
        y_c = torch.floor((trajs_xy[..., 1] + self.gt_scale / 2.0) / float(self.gt_scale)).to(torch.long)
        x_c = x_c.clamp(0, max(0, w8 - 1))
        y_c = y_c.clamp(0, max(0, h8 - 1))
        gt_cls_ids_S = (y_c * w8 + x_c).to(torch.long)
        gt_cls_ids_S = gt_cls_ids_S.clone()
        gt_cls_ids_S[~valids] = last_cls

        gt_cls_ids_vis_S = valids.clone()

        images_out = images_t if self.fp16 else images_t.to(torch.float32)

        return {
            "images": images_out,
            "trajs": trajs,
            "visibles": visibles,
            "valids": valids,
            "occs": occs,
            "gt_cls_ids_S": gt_cls_ids_S,
            "gt_cls_ids_vis_S": gt_cls_ids_vis_S,
            "dataset_name": "MegaDepthMultiView",
            "scene_name": self.scene_id,
        }


__all__ = ["MegaDepthMultiViewDataset"]
