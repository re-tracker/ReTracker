from __future__ import annotations

from omegaconf import OmegaConf


def _base_tracking_cfg() -> object:
    return OmegaConf.create(
        {
            "dataset_name": ["dummy"],
            "crop_size": [64, 64],
            "n_per_image": 160,
            "n_per_image_k": 111,
            "s": 24,
            "s_frames": 24,
            "s_k": 24,
            "s_frames_k": 24,
            "s_e": 24,
            "data_root": "./data/flyingthings",
            "data_root_k": "./data/panning_movie",
            "data_root_m": "./data/kubrics",
            "data_root_e": "./data/k_epic",
            "data_root_c3k": "./data/c3k",
            "subset": "all",
            "subset_k": "train[:99%]",
            "use_augs": False,
            "use_augs_m": False,
            "subset_m": "all",
            "n_per_image_m": 160,
            "s_frames_m": 24,
            "s_m": 24,
            "N_per_image_c3k": 160,
            "S_c3k": 24,
            "S_frames_c3k": 24,
            "n_per_image_p": 160,
            "s_p": 8,
            "subset_p": "sample",
            "use_augs_p": False,
            "version": "ad",
            "occ_version": "al",
            "force_twice_vis": True,
            "force_last_vis": False,
            "force_all_inb": False,
            "max_occ": 10,
        }
    )


def test_build_tracking_datasets_skips_unavailable_placeholders() -> None:
    from retracker.training.dataset_builders.tracking_builder import build_tracking_datasets

    cfg = _base_tracking_cfg()
    cfg.dataset_name = ["flyingthings", "kubrics", "cotracker3_kubric", "k_epic"]

    datasets = build_tracking_datasets(cfg, mode="train", rank=0, world_size=1)
    assert datasets == []


def test_panning_movie_uses_dataset_specific_n_per_image_k(monkeypatch) -> None:
    import retracker.training.dataset_builders.tracking_builder as tb

    cfg = _base_tracking_cfg()

    captured: dict[str, object] = {}

    class _FakeKubricData:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = type("_FakeModule", (), {"KubricData": _FakeKubricData})

    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "retracker.data.datasets.kubric_movie" and fromlist:
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)

    ds = tb._build_panning_movie(cfg, mode="train")
    assert ds is not None
    assert int(captured["N"]) == 111


def test_k_epic_uses_n_per_image_e_with_fallback(monkeypatch) -> None:
    import retracker.training.dataset_builders.tracking_builder as tb

    cfg = _base_tracking_cfg()
    cfg.n_per_image = 160
    cfg.n_per_image_e = 88

    captured: dict[str, object] = {}

    class _FakeKEpic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = type("_FakeModule", (), {"KubricMovifEpicDataset": _FakeKEpic})

    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "retracker.data.datasets.cotracker_movie" and fromlist:
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)

    ds = tb._build_k_epic(cfg, mode="train")
    assert ds is not None
    assert int(captured["traj_per_sample"]) == 88

    del cfg["n_per_image_e"]
    captured.clear()
    ds2 = tb._build_k_epic(cfg, mode="train")
    assert ds2 is not None
    assert int(captured["traj_per_sample"]) == 160


def test_build_tracking_datasets_handles_missing_dataset_name() -> None:
    from retracker.training.dataset_builders.tracking_builder import build_tracking_datasets

    cfg = _base_tracking_cfg()
    del cfg["dataset_name"]

    datasets = build_tracking_datasets(cfg, mode="train", rank=0, world_size=1)
    assert datasets == []


def test_pointodyssey_uses_shared_fallback_fields(monkeypatch) -> None:
    import retracker.training.dataset_builders.tracking_builder as tb

    cfg = OmegaConf.create(
        {
            "dataset_name": ["pointodyssey"],
            "crop_size": [64, 64],
            "data_root": "./data/flyingthings",
            "subset": "sample",
            "mode": "videos",
            "use_augs": False,
            "n_per_image": 160,
            "s": 24,
            "seed": 42,
        }
    )

    captured: dict[str, object] = {}

    class _FakePointOdyssey:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = type("_FakeModule", (), {"PointOdysseyDataset": _FakePointOdyssey})
    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "retracker.data.datasets.pointodyssey" and fromlist:
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)

    ds = tb._build_pointodyssey(cfg, mode="train", rank=0, world_size=1)
    assert ds is not None
    assert captured["dataset_location"] == "./data/flyingthings"
    assert int(captured["N"]) == 160
    assert int(captured["S"]) == 24
    assert captured["use_augs"] is False


def test_panning_movie_returns_none_when_data_root_missing() -> None:
    import retracker.training.dataset_builders.tracking_builder as tb

    cfg = OmegaConf.create(
        {
            "crop_size": [64, 64],
            "n_per_image": 160,
            "s": 24,
            "s_frames": 24,
            "subset": "train[:99%]",
        }
    )

    ds = tb._build_panning_movie(cfg, mode="train")
    assert ds is None


def test_build_tracking_datasets_skips_dataset_without_len(monkeypatch) -> None:
    import retracker.training.dataset_builders.tracking_builder as tb

    cfg = OmegaConf.create(
        {
            "dataset_name": ["panning_movie"],
            "crop_size": [64, 64],
            "n_per_image_k": 111,
            "s_k": 24,
            "s_frames_k": 24,
            "subset_k": "train[:99%]",
            "data_root_k": "./data/panning_movie",
        }
    )

    class _NoLenKubricData:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = type("_FakeModule", (), {"KubricData": _NoLenKubricData})
    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "retracker.data.datasets.kubric_movie" and fromlist:
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)

    datasets = tb.build_tracking_datasets(cfg, mode="train", rank=0, world_size=1)
    assert datasets == []


def test_build_tracking_datasets_accepts_len_hint_for_lazy_dataset(monkeypatch) -> None:
    import retracker.training.dataset_builders.tracking_builder as tb

    cfg = OmegaConf.create(
        {
            "dataset_name": ["panning_movie"],
            "crop_size": [64, 64],
            "n_per_image_k": 111,
            "s_k": 24,
            "s_frames_k": 24,
            "subset_k": "train[:99%]",
            "data_root_k": "./data/panning_movie",
            "panning_movie_length_hint": 123,
        }
    )

    class _NoLenKubricData:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __getitem__(self, index):
            return {"index": index}

    module = type("_FakeModule", (), {"KubricData": _NoLenKubricData})
    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "retracker.data.datasets.kubric_movie" and fromlist:
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)

    datasets = tb.build_tracking_datasets(cfg, mode="train", rank=0, world_size=1)
    assert len(datasets) == 1
    assert len(datasets[0]) == 123
