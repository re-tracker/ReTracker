from __future__ import annotations

"""Create a tiny, local MegaDepth-like dataset for smoke training.

This is meant for quick local sanity checks when you don't have the full
MegaDepth dataset mounted. It writes into the repo-local `data/` directory
(which is gitignored).

It generates:
- 4 grayscale images + 4 depth PNGs under `data/megadepth/`
- Minimal scene_info `.npz` (pickled dict) under the expected index roots
- train/val/test list files

The goal is to make configs like:
  configs/train/debug/matching_megadepth_multiview.yaml
run out-of-the-box for ~10 steps.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _write_gray_png(path: Path, size: int = 64) -> None:
    import cv2

    # Deterministic pattern (not pure constant) to avoid degenerate statistics.
    yy, xx = np.mgrid[:size, :size]
    img = ((xx + yy) % 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _write_depth_png(path: Path, size: int = 64, depth_m: float = 1.0) -> None:
    import cv2

    depth_mm = np.full((size, size), int(depth_m * 1000.0), dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), depth_mm)
    if not ok:
        raise RuntimeError(f"Failed to write depth: {path}")


def _write_list(path: Path, scene_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scene_name + "\n", encoding="utf-8")


def _write_scene_info(path: Path, dataset_name: str, image_paths: list[str], depth_paths: list[str]) -> None:
    # Minimal adjacency: anchor view 0 has 3 neighbors.
    scene_info = {
        "pair_infos": [((0, 1), 0.9), ((0, 2), 0.9), ((0, 3), 0.9)],
        "dataset_name": dataset_name,
        "image_paths": image_paths,
        "depth_paths": depth_paths,
        "intrinsics": np.stack([np.eye(3, dtype=np.float32)] * len(image_paths), axis=0),
        "poses": np.stack([np.eye(4, dtype=np.float32)] * len(image_paths), axis=0),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(scene_info, f)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_name", type=str, default="dummy_megadepth_mv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = _repo_root()
    data_root = root / "data"

    dataset_dir = data_root / "megadepth"
    index_root = dataset_dir / "indexs" / "megadepth_indices"
    train_list = index_root / "trainvaltest_list" / "train_debug_list.txt"
    val_list = index_root / "trainvaltest_list" / "val_list.txt"
    test_list = index_root / "trainvaltest_list" / "test_list.txt"

    # If indices exist and not forcing, do nothing.
    if train_list.exists() and not args.force:
        print(f"[dummy_megadepth] Found existing list: {train_list} (skip; use --force to overwrite)")
        return 0

    # Images + depths.
    image_names = ["a.png", "b.png", "c.png", "d.png"]
    depth_names = [f"depths/{n}" for n in image_names]

    for name in image_names:
        _write_gray_png(dataset_dir / name, size=64)
    for name in image_names:
        _write_depth_png(dataset_dir / "depths" / name, size=64, depth_m=1.0)

    # Indices + lists.
    _write_list(train_list, args.scene_name)
    _write_list(val_list, args.scene_name)
    _write_list(test_list, args.scene_name)

    scene_train = index_root / "scene_info_0.1_0.7" / f"{args.scene_name}.npz"
    scene_val = index_root / "scene_info_val_1500" / f"{args.scene_name}.npz"
    scene_test = index_root / "scene_info_val_1500" / f"{args.scene_name}.npz"

    for p in (scene_train, scene_val, scene_test):
        _write_scene_info(p, dataset_name="megadepth", image_paths=image_names, depth_paths=depth_names)

    print("[dummy_megadepth] Wrote tiny MegaDepth-like dataset for smoke training:")
    print(f"  images: {dataset_dir}")
    print(f"  index_root: {index_root}")
    print(f"  train_list: {train_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

