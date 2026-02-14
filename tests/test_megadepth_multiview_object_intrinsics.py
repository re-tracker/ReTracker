from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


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


def test_megadepth_multiview_accepts_object_dtype_intrinsics_and_poses(tmp_path: Path) -> None:
    from retracker.data.datasets.megadepth_multiview import MegaDepthMultiViewDataset

    dataset_root = tmp_path / "megadepth"
    _write_gray_png(dataset_root / "a.png")
    _write_gray_png(dataset_root / "b.png")
    _write_depth_png(dataset_root / "depths" / "a.png")
    _write_depth_png(dataset_root / "depths" / "b.png")

    intrinsics_obj = np.empty((2,), dtype=object)
    intrinsics_obj[0] = np.eye(3, dtype=np.float32)
    intrinsics_obj[1] = np.eye(3, dtype=np.float32)

    poses_obj = np.empty((2,), dtype=object)
    poses_obj[0] = np.eye(4, dtype=np.float32)
    poses_obj[1] = np.eye(4, dtype=np.float32)

    scene_info = {
        "pair_infos": [((0, 1), 0.9)],
        "dataset_name": "megadepth",
        "image_paths": ["a.png", "b.png"],
        "depth_paths": ["depths/a.png", "depths/b.png"],
        "intrinsics": intrinsics_obj,
        "poses": poses_obj,
    }

    fake_npz = tmp_path / "scene_info_multiview_object_intrinsics.npz"
    with fake_npz.open("wb") as file:
        pickle.dump(scene_info, file)

    dataset = MegaDepthMultiViewDataset(
        root_dir=str(tmp_path),
        npz_path=str(fake_npz),
        mode="train",
        min_overlap_score=0.0,
        img_resize=[64, 64],
        df=1,
        img_padding=True,
        read_gray=True,
        read_depth=True,
        num_frames=2,
        num_points=8,
        seed=0,
    )

    assert len(dataset) > 0
    sample = dataset[0]
    assert sample["images"].shape[0] == 2

