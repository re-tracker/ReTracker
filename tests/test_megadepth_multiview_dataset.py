from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def _write_gray_png(path: Path, size: int = 64, value: int = 127) -> None:
    import cv2

    img = np.full((size, size), value, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)


def _write_depth_png(path: Path, size: int = 64, depth_m: float = 1.0) -> None:
    import cv2

    depth_mm = np.full((size, size), int(depth_m * 1000.0), dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), depth_mm)


def test_megadepth_multiview_dataset_returns_tracking_style_sample(tmp_path: Path) -> None:
    from retracker.data.datasets.megadepth_multiview import MegaDepthMultiViewDataset

    dataset_root = tmp_path / "megadepth"
    # Create 4 dummy views + depths.
    for name in ("a", "b", "c", "d"):
        _write_gray_png(dataset_root / f"{name}.png")
        _write_depth_png(dataset_root / "depths" / f"{name}.png")

    scene_info = {
        "pair_infos": [((0, 1), 0.9), ((0, 2), 0.9), ((0, 3), 0.9)],
        "dataset_name": "megadepth",
        "image_paths": ["a.png", "b.png", "c.png", "d.png"],
        "depth_paths": ["depths/a.png", "depths/b.png", "depths/c.png", "depths/d.png"],
        "intrinsics": np.stack([np.eye(3)] * 4, axis=0),
        "poses": np.stack([np.eye(4)] * 4, axis=0),
    }

    fake_npz = tmp_path / "scene_info_fake.npz"
    with fake_npz.open("wb") as f:
        pickle.dump(scene_info, f)

    ds = MegaDepthMultiViewDataset(
        root_dir=str(tmp_path),
        npz_path=str(fake_npz),
        mode="train",
        min_overlap_score=0.0,
        img_resize=[64, 64],
        df=1,
        img_padding=True,
        read_gray=True,
        read_depth=True,
        num_frames=4,
        num_points=8,
        seed=0,
    )

    sample = ds[0]
    assert "images" in sample
    assert "trajs" in sample
    assert "valids" in sample
    assert "gt_cls_ids_S" in sample
    assert "image0" not in sample
    assert "image1" not in sample

    images = sample["images"]
    trajs = sample["trajs"]
    valids = sample["valids"]
    gt_cls_ids_S = sample["gt_cls_ids_S"]

    assert isinstance(images, torch.Tensor)
    assert images.shape[:2] == (4, 1)  # T, C
    assert trajs.shape == (4, 8, 2)
    assert valids.shape == (4, 8)
    assert gt_cls_ids_S.shape == (4, 8)

    # Identity poses + constant depth should warp points to themselves.
    for t in range(1, 4):
        mask = valids[t]
        if torch.any(mask):
            assert torch.allclose(trajs[t, mask], trajs[0, mask], atol=1e-2)
