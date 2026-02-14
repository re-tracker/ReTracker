from __future__ import annotations

from omegaconf import OmegaConf


def test_matching_builder_test_mode_defaults_to_val_split(monkeypatch, tmp_path):
    """`mode='test'` should not use the held-out TEST split by default."""
    import retracker.training.dataset_builders.matching_builder as matching_builder

    val_list = tmp_path / "val_list.txt"
    val_list.write_text("val_scene\n", encoding="utf-8")

    test_list = tmp_path / "test_list.txt"
    test_list.write_text("test_scene\n", encoding="utf-8")

    cfg = OmegaConf.create(
        {
            "DATASET": {
                "VAL_DATA_ROOT": str(tmp_path / "val_root"),
                "VAL_DATA_SOURCE": "MegaDepth",
                "VAL_NPZ_ROOT": str(tmp_path / "val_npz"),
                "VAL_LIST_PATH": str(val_list),
                "TEST_DATA_ROOT": str(tmp_path / "test_root"),
                "TEST_DATA_SOURCE": "MegaDepth",
                "TEST_NPZ_ROOT": str(tmp_path / "test_npz"),
                "TEST_LIST_PATH": str(test_list),
                "MIN_OVERLAP_SCORE_TRAIN": 0.1,
                "MIN_OVERLAP_SCORE_TEST": 0.0,
                "AUGMENTATION_TYPE": None,
            }
        }
    )

    called: dict[str, object] = {}

    def fake_build_scene_datasets(
        *,
        data_root,
        data_source,
        npz_names,
        npz_root,
        sample_ratio,
        config,
        augment_fn,
        mode,
        min_overlap_score,
        rank,
    ):
        _ = data_root, data_source, npz_root, sample_ratio, config, augment_fn, min_overlap_score, rank
        called["npz_names"] = list(npz_names)
        called["mode"] = mode
        return [object()]

    monkeypatch.setattr(matching_builder, "_build_scene_datasets", fake_build_scene_datasets)

    datasets, _ = matching_builder.build_matching_datasets(cfg, mode="test", rank=0, world_size=1, seed=0)

    assert len(datasets) == 1
    assert called["mode"] == "val"
    assert called["npz_names"] == ["val_scene"]


def test_unified_datamodule_test_dataloader_uses_val_split():
    """UnifiedDataModule should mirror val_dataloader for test by default."""
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking"],
            "batch_size": 1,
            "num_workers": 0,
            "pin_memory": False,
            "n_samples_per_subset": 1,
            "shuffle": False,
        },
        video_config={
            "dataset": {
                "dataset_name": "dummy",
                "crop_size": [32, 32],
                "n_per_image": 8,
                "s": 4,
                "s_frames": 4,
                "seed": 0,
            }
        },
    )

    dm.setup("fit")
    loader = dm.test_dataloader()
    assert loader.dataset is dm.val_dataset

