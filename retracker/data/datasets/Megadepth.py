"""MegaDepth dataset wrapper used for image matching training.

This file is a lightly adapted version of the project's historical MegaDepth
loader. It returns per-pair data (image0/image1, depth, poses, intrinsics, etc.)
used by matching supervision utilities.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from retracker.data.datasets.io import read_megadepth_depth, read_megadepth_gray
from retracker.utils.rich_utils import CONSOLE


class MegaDepthDataset(Dataset):
    """Manage one MegaDepth scene (.npz with pair_infos)."""

    def __init__(
        self,
        root_dir: str,
        npz_path: str,
        mode: str = "train",
        min_overlap_score: float = 0.4,
        img_resize: Optional[list[int]] = None,
        df: Optional[int] = None,
        img_padding: bool = False,
        depth_padding: bool = False,
        augment_fn=None,
        testNpairs: int = 300,
        fp16: bool = False,
        fix_bias: bool = False,
        read_depth: bool = False,
        sample_ratio: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.root_dir = str(root_dir)
        self.mode = str(mode)
        self.scene_id = osp.basename(npz_path).split(".")[0]
        self.sample_ratio = float(sample_ratio)

        if mode == "test" and min_overlap_score > 0:
            CONSOLE.print("[yellow]min_overlap_score!=0 in test mode; forcing to 0[/yellow]")
            min_overlap_score = -3.0

        # MegaDepth indices in this repo may be stored either as a real `.npz`
        # (NpzFile with `.files`) or as a pickled python dict (historical format
        # sometimes saved with `.npz` extension). Support both.
        scene_info_obj = np.load(npz_path, allow_pickle=True)
        try:
            if isinstance(scene_info_obj, dict):
                scene_info = scene_info_obj
            else:
                scene_info = {k: scene_info_obj[k] for k in scene_info_obj.files}
        finally:
            if hasattr(scene_info_obj, "close"):
                try:
                    scene_info_obj.close()
                except Exception:
                    pass

        if mode == "test":
            pair_infos = scene_info["pair_infos"][:testNpairs].copy()
        else:
            pair_infos = scene_info["pair_infos"].copy()

        # Keep the rest of scene_info for intrinsics/poses/etc.
        self.scene_info = {k: scene_info[k] for k in scene_info.keys() if k != "pair_infos"}

        self.pair_infos = [pi for pi in pair_infos if pi[1] > min_overlap_score]

        if mode == "train":
            if img_resize is None or not img_padding or not depth_padding:
                raise ValueError("Training MegaDepth requires img_resize + img_padding + depth_padding")

        self.img_resize = img_resize
        self.df = df
        self.img_padding = img_padding
        self.depth_max_size = 2000 if depth_padding else None

        self.dataset_name = self.scene_info.get("dataset_name", "megadepth")
        self.load_origin_rgb = bool(kwargs.get("load_origin_rgb", False))
        self.read_gray = bool(kwargs.get("read_gray", True))

        self.augment_fn = augment_fn if mode == "train" else None
        self.coarse_scale = kwargs.get("coarse_scale", 0.125)
        self.dino_scale = kwargs.get("dino_scale", 1 / 16)

        self.fp16 = bool(fp16)
        self.fix_bias = bool(fix_bias)
        if self.fix_bias:
            self.df = 1
        self.read_depth = bool(read_depth)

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

        self.pair_infos = self._filter_pairs_with_valid_paths(self.pair_infos)

    def __len__(self) -> int:
        return len(self.pair_infos)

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
            f"MegaDepth scene metadata field '{field_name}' has unsupported shape {tuple(array.shape)}; "
            f"expected trailing shape {matrix_shape}"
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

        # 1) Fast path: object array of numeric scalars/tensors.
        try:
            numeric = raw.astype(np.float32)
            matrices = cls._reshape_matrix_array(numeric, matrix_shape, field_name)
            valid_mask = np.isfinite(matrices).all(axis=(1, 2))
            return matrices, valid_mask
        except Exception:
            pass

        # 2) Fallback: object array/list where each item is a matrix.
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
                item_array = np.asarray(item)
                if item_array.dtype == np.object_:
                    item_array = item_array.astype(np.float32)
                else:
                    item_array = item_array.astype(np.float32, copy=False)
                item_matrix = cls._reshape_matrix_array(item_array, matrix_shape, field_name)
            except Exception:
                rows.append(_invalid_placeholder())
                valid_entries.append(False)
                continue

            for row in item_matrix:
                rows.append(row)
                valid_entries.append(bool(np.isfinite(row).all()))

        if not rows:
            raise TypeError(f"MegaDepth scene metadata field '{field_name}' is empty")

        return np.stack(rows, axis=0), np.asarray(valid_entries, dtype=bool)

    def _pair_has_required_paths(self, pair_info: Any) -> bool:
        try:
            idx0, idx1 = pair_info[0]
            idx0 = int(idx0)
            idx1 = int(idx1)
        except Exception:
            return False

        n_images = len(self._image_paths_default)
        if idx0 < 0 or idx1 < 0 or idx0 >= n_images or idx1 >= n_images:
            return False

        if self._image_paths_default[idx0] is None or self._image_paths_default[idx1] is None:
            return False

        if idx0 >= int(self._intrinsics.shape[0]) or idx1 >= int(self._intrinsics.shape[0]):
            return False
        if not bool(self._intrinsics_valid[idx0]) or not bool(self._intrinsics_valid[idx1]):
            return False

        if idx0 >= int(self._poses_np.shape[0]) or idx1 >= int(self._poses_np.shape[0]):
            return False
        if not bool(self._poses_valid[idx0]) or not bool(self._poses_valid[idx1]):
            return False

        if self.read_depth:
            n_depths = len(self._depth_paths)
            if idx0 >= n_depths or idx1 >= n_depths:
                return False
            if self._depth_paths[idx0] is None or self._depth_paths[idx1] is None:
                return False

        return True

    def _filter_pairs_with_valid_paths(self, pair_infos: list[Any]) -> list[Any]:
        valid_pairs = []
        dropped = 0
        for pair_info in pair_infos:
            if self._pair_has_required_paths(pair_info):
                valid_pairs.append(pair_info)
            else:
                dropped += 1

        if dropped > 0:
            CONSOLE.print(
                f"[yellow]MegaDepth {self.scene_id}: dropped {dropped} pair(s) with invalid image/depth paths[/yellow]"
            )
        return valid_pairs

    def _resolve_image_path(self, index: int) -> str:
        cached = self._image_paths_resolved[index]
        if cached is not None:
            return cached

        img_path = self._image_paths_default[index]
        if img_path is None:
            raise RuntimeError(
                f"MegaDepth scene {self.scene_id}: image_paths[{index}] is None/invalid"
            )
        if osp.exists(img_path):
            self._image_paths_resolved[index] = img_path
            return img_path

        # Some MegaDepth variants don't preserve undistorted images; fall back to raw image folder.
        base = osp.basename(img_path)
        depth_abs = self._depth_paths[index]
        if depth_abs is None:
            self._image_paths_resolved[index] = img_path
            return img_path
        base_path = depth_abs.split("/depths/")[0]
        resolved = osp.join(base_path, "imgs", base)
        self._image_paths_resolved[index] = resolved
        return resolved

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pair_info = self.pair_infos[idx]
        if len(pair_info) == 3:
            (idx0, idx1), overlap_score, _central_matches = pair_info
            _ = overlap_score
        elif len(pair_info) == 2:
            (idx0, idx1), overlap_score = pair_info
            _ = overlap_score
        else:
            raise NotImplementedError

        img_name0 = self._resolve_image_path(int(idx0))
        img_name1 = self._resolve_image_path(int(idx1))

        image0, mask0, scale0, origin_img_size0 = read_megadepth_gray(
            img_name0, self.img_resize, self.df, self.img_padding, None, read_gray=self.read_gray
        )
        image1, mask1, scale1, origin_img_size1 = read_megadepth_gray(
            img_name1, self.img_resize, self.df, self.img_padding, None, read_gray=self.read_gray
        )

        if self.read_depth and self.mode in {"train", "val", "test"}:
            depth_path0 = self._depth_paths[int(idx0)]
            depth_path1 = self._depth_paths[int(idx1)]
            if depth_path0 is None or depth_path1 is None:
                raise RuntimeError(
                    f"MegaDepth scene {self.scene_id}: missing depth path for pair ({idx0}, {idx1})"
                )
            depth0 = read_megadepth_depth(
                depth_path0,
                pad_to=self.depth_max_size,
            )
            depth1 = read_megadepth_depth(
                depth_path1,
                pad_to=self.depth_max_size,
            )
        else:
            depth0 = depth1 = torch.tensor([])

        K0 = self._intrinsics[int(idx0)]
        K1 = self._intrinsics[int(idx1)]

        # Relative pose: T_0to1 = T1 * inv(T0)
        T_0to1 = torch.from_numpy(self._poses_np[int(idx1)] @ self._poses_inv_np[int(idx0)])[
            :4, :4
        ]
        T_1to0 = torch.from_numpy(self._poses_np[int(idx0)] @ self._poses_inv_np[int(idx1)])[
            :4, :4
        ]

        if self.fp16:
            image0 = image0.half()
            image1 = image1.half()
            depth0 = depth0.half()
            depth1 = depth1.half()
            scale0 = scale0.half()
            scale1 = scale1.half()

        data: Dict[str, Any] = {
            "image0": image0,
            "image1": image1,
            "depth0": depth0,
            "depth1": depth1,
            "T_0to1": T_0to1,
            "T_1to0": T_1to0,
            "K0": K0,
            "K1": K1,
            "homography": torch.zeros((3, 3), dtype=torch.float32),
            "norm_pixel_mat": torch.zeros((3, 3), dtype=torch.float32),
            "homo_sample_normed": torch.zeros((3, 3), dtype=torch.float32),
            "origin_img_size0": origin_img_size0,
            "origin_img_size1": origin_img_size1,
            "scale0": scale0,
            "scale1": scale1,
            "dataset_name": "MegaDepth",
            "scene_id": self.scene_id,
            "pair_id": idx,
            "pair_names": (img_name0, img_name1),
            "rel_pair_names": (
                self.scene_info["image_paths"][idx0],
                self.scene_info["image_paths"][idx1],
            ),
        }

        # Downsample masks for coarse supervision.
        if mask0 is not None:
            if self.coarse_scale:
                if self.fix_bias:
                    size = ((image0.shape[1] - 1) // 8 + 1, (image0.shape[2] - 1) // 8 + 1)
                    ts0, ts1 = F.interpolate(
                        torch.stack([mask0, mask1], dim=0)[None].float(),
                        size=size,
                        mode="nearest",
                    )[0].bool()
                else:
                    ts0, ts1 = F.interpolate(
                        torch.stack([mask0, mask1], dim=0)[None].float(),
                        scale_factor=self.coarse_scale,
                        mode="nearest",
                    )[0].bool()
                data.update({"mask0": ts0, "mask1": ts1})

            if self.dino_scale:
                if self.fix_bias:
                    size = ((image0.shape[1] - 1) // 16 + 1, (image0.shape[2] - 1) // 16 + 1)
                    ts0, ts1 = F.interpolate(
                        torch.stack([mask0, mask1], dim=0)[None].float(),
                        size=size,
                        mode="nearest",
                    )[0].bool()
                else:
                    ts0, ts1 = F.interpolate(
                        torch.stack([mask0, mask1], dim=0)[None].float(),
                        scale_factor=self.dino_scale,
                        mode="nearest",
                    )[0].bool()
                data.update({"mask0_dino": ts0, "mask1_dino": ts1})

        if self.load_origin_rgb:
            from PIL import Image

            data.update(
                {
                    "image0_rgb_origin": torch.from_numpy(np.array(Image.open(img_name0).convert("RGB")))
                    .permute(2, 0, 1)
                    / 255.0,
                    "image1_rgb_origin": torch.from_numpy(np.array(Image.open(img_name1).convert("RGB")))
                    .permute(2, 0, 1)
                    / 255.0,
                }
            )

        return data


__all__ = ["MegaDepthDataset"]
