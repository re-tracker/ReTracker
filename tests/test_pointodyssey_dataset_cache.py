from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _write_gray_jpg(path: Path, h: int, w: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = (rng.random((h, w)) * 255).astype(np.uint8)
    ok = cv2.imwrite(str(path), img)
    assert ok, f"Failed to write image: {path}"


def test_pointodyssey_anno_cache_reuses_npz(tmp_path: Path, monkeypatch):
    from retracker.data.datasets import pointodyssey as pointodyssey_mod
    from retracker.data.datasets.pointodyssey import PointOdysseyDataset

    root = tmp_path / "pointodyssey"
    scene = root / "train" / "scene0"
    rgb_dir = scene / "rgbs"
    rgb_dir.mkdir(parents=True)

    t_total, n_total = 10, 32
    h, w = 48, 64
    for i in range(t_total):
        _write_gray_jpg(rgb_dir / f"rgb_{i:05d}.jpg", h=h, w=w, seed=i)

    trajs_2d = np.zeros((t_total, n_total, 2), dtype=np.float32)
    trajs_2d[..., 0] = np.linspace(0, w - 1, n_total, dtype=np.float32)[None, :]
    trajs_2d[..., 1] = np.linspace(0, h - 1, n_total, dtype=np.float32)[None, :]
    valids = np.ones((t_total, n_total), dtype=np.bool_)
    visibs = np.ones((t_total, n_total), dtype=np.bool_)
    np.savez(scene / "anno.npz", trajs_2d=trajs_2d, valids=valids, visibs=visibs)

    load_calls = {"n": 0}
    orig_load = np.load

    def counted_load(*args, **kwargs):
        load_calls["n"] += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(pointodyssey_mod.np, "load", counted_load)

    ds = PointOdysseyDataset(
        dataset_location=str(root),
        dset="train",
        N=8,
        S=4,
        crop_size=(32, 32),
        videos_per_scene=5,
        anno_cache_size=1,
        seed=0,
    )

    _ = ds[0]
    _ = ds[1]
    _ = ds[2]
    assert load_calls["n"] == 1


def test_pointodyssey_load_images_reads_each_frame_once(tmp_path: Path, monkeypatch):
    from retracker.data.datasets import pointodyssey as pointodyssey_mod
    from retracker.data.datasets.pointodyssey import PointOdysseyDataset

    root = tmp_path / "pointodyssey"
    scene = root / "train" / "scene0"
    rgb_dir = scene / "rgbs"
    rgb_dir.mkdir(parents=True)

    t_total, n_total = 8, 16
    h, w = 32, 32
    for i in range(t_total):
        _write_gray_jpg(rgb_dir / f"rgb_{i:05d}.jpg", h=h, w=w, seed=100 + i)

    trajs_2d = np.zeros((t_total, n_total, 2), dtype=np.float32)
    trajs_2d[..., 0] = np.linspace(0, w - 1, n_total, dtype=np.float32)[None, :]
    trajs_2d[..., 1] = np.linspace(0, h - 1, n_total, dtype=np.float32)[None, :]
    valids = np.ones((t_total, n_total), dtype=np.bool_)
    np.savez(scene / "anno.npz", trajs_2d=trajs_2d, valids=valids)

    imread_calls = {"n": 0}
    orig_imread = pointodyssey_mod.cv2.imread

    def counted_imread(*args, **kwargs):
        imread_calls["n"] += 1
        return orig_imread(*args, **kwargs)

    monkeypatch.setattr(pointodyssey_mod.cv2, "imread", counted_imread)

    ds = PointOdysseyDataset(
        dataset_location=str(root),
        dset="train",
        N=4,
        S=4,
        crop_size=(32, 32),
        videos_per_scene=1,
        anno_cache_size=0,
        seed=0,
    )

    _ = ds[0]
    assert imread_calls["n"] == ds.S

