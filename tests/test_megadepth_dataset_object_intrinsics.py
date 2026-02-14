from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def test_megadepth_dataset_accepts_object_dtype_intrinsics_and_poses(tmp_path: Path) -> None:
    from retracker.data.datasets.Megadepth import MegaDepthDataset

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
        "depth_paths": ["depths/a.h5", "depths/b.h5"],
        "intrinsics": intrinsics_obj,
        "poses": poses_obj,
    }

    fake_npz = tmp_path / "scene_info_object_intrinsics.npz"
    with fake_npz.open("wb") as file:
        pickle.dump(scene_info, file)

    dataset = MegaDepthDataset(
        root_dir=str(tmp_path),
        npz_path=str(fake_npz),
        mode="test",
        min_overlap_score=0.0,
    )

    assert len(dataset) == 1

