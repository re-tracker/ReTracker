from __future__ import annotations


def test_unified_data_module_reads_task_specific_n_samples_overrides() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking", "matching"],
            "n_samples_per_subset": 25,
            "n_samples_per_subset_tracking": 5000,
            "n_samples_per_subset_matching": 25,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        matching_config={"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
    )

    assert int(dm.n_samples_per_subset) == 25
    assert int(dm.n_samples_per_subset_tracking) == 5000
    assert int(dm.n_samples_per_subset_matching) == 25


def test_task_specific_override_defaults_to_local_budget_per_world_size() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking"],
            "n_samples_per_subset": 25,
            "n_samples_per_subset_tracking": 5000,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
    )

    assert dm._to_local_subset_samples(5000, world_size=1) == 5000
    assert dm._to_local_subset_samples(5000, world_size=24) == 5000


def test_task_specific_override_can_be_interpreted_as_global_budget() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking"],
            "n_samples_per_subset": 25,
            "n_samples_per_subset_tracking": 5000,
            "task_n_samples_overrides_are_global": True,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
    )

    assert dm._to_local_subset_samples(5000, world_size=24) == 208


def test_task_specific_global_flags_can_be_set_per_task() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking", "matching"],
            "n_samples_per_subset": 25,
            "n_samples_per_subset_tracking": 5000,
            "n_samples_per_subset_matching": 25,
            "task_n_samples_overrides_are_global": False,
            "n_samples_per_subset_tracking_is_global": True,
            "n_samples_per_subset_matching_is_global": False,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        matching_config={"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
    )

    assert dm._task_subset_override_is_global("tracking") is True
    assert dm._task_subset_override_is_global("matching") is False
    assert dm._to_local_subset_samples(
        5000,
        world_size=24,
        treat_as_global=dm._task_subset_override_is_global("tracking"),
    ) == 208


def test_task_specific_global_flags_fallback_to_legacy_switch() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking", "matching"],
            "n_samples_per_subset": 25,
            "n_samples_per_subset_tracking": 5000,
            "n_samples_per_subset_matching": 25,
            "task_n_samples_overrides_are_global": True,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        matching_config={"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
    )

    assert dm._task_subset_override_is_global("tracking") is True
    assert dm._task_subset_override_is_global("matching") is True


def test_auto_align_matching_to_tracking_steps_by_capping_samples() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule, UnifiedDatasetWrapper
    from retracker.data.datasets.dummy_tracking import DummyTrackingDataset

    tracking_raw = DummyTrackingDataset(length=64, sequence_length=4, num_points=8, image_size=(32, 32))
    matching_raw = DummyTrackingDataset(length=64, sequence_length=4, num_points=8, image_size=(32, 32))

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking", "matching"],
            "n_samples_per_subset": 1,
            "n_samples_per_subset_tracking": 5000,
            "n_samples_per_subset_tracking_is_global": True,
            "n_samples_per_subset_matching": 25,
            "auto_align_matching_to_tracking_steps": True,
            "matching_to_tracking_step_ratio": 1.0,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        matching_config={"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
    )

    tracking_wrapped = UnifiedDatasetWrapper(
        tracking_raw,
        {"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        sample_ratio=1.0,
        task_type="tracking",
        dataset_name="dummy",
    )
    tracking_wrapped.n_samples_per_subset_override = 156

    matching_wrapped = UnifiedDatasetWrapper(
        matching_raw,
        {"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
        sample_ratio=0.1,
        task_type="matching",
        dataset_name="megadepth",
    )
    matching_wrapped.n_samples_per_subset_override = 2000

    aligned = dm._align_matching_budget_to_tracking(
        [matching_wrapped],
        [tracking_wrapped],
        world_size=32,
        rank=0,
    )

    assert len(aligned) == 1
    assert int(aligned[0].n_samples_per_subset_override) == 10


def test_auto_align_matching_to_tracking_steps_can_prune_scene_subsets() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule, UnifiedDatasetWrapper
    from retracker.data.datasets.dummy_tracking import DummyTrackingDataset

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking", "matching"],
            "n_samples_per_subset": 1,
            "n_samples_per_subset_tracking": 5000,
            "n_samples_per_subset_tracking_is_global": True,
            "n_samples_per_subset_matching": 25,
            "auto_align_matching_to_tracking_steps": True,
            "matching_to_tracking_step_ratio": 1.0,
            "batch_size": 1,
            "num_workers": 0,
            "seed": 66,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        matching_config={"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
    )

    tracking_raw = DummyTrackingDataset(length=64, sequence_length=4, num_points=8, image_size=(32, 32))
    tracking_wrapped = UnifiedDatasetWrapper(
        tracking_raw,
        {"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
        sample_ratio=1.0,
        task_type="tracking",
        dataset_name="dummy",
    )
    tracking_wrapped.n_samples_per_subset_override = 156

    matching_datasets = []
    for index in range(300):
        raw = DummyTrackingDataset(length=64, sequence_length=4, num_points=8, image_size=(32, 32))
        wrapped = UnifiedDatasetWrapper(
            raw,
            {"DATASET": {"TRAIN_DATA_SOURCE": ["MegaDepth"]}},
            sample_ratio=0.1,
            task_type="matching",
            dataset_name=f"megadepth_{index}",
        )
        wrapped.n_samples_per_subset_override = 10
        matching_datasets.append(wrapped)

    aligned = dm._align_matching_budget_to_tracking(
        matching_datasets,
        [tracking_wrapped],
        world_size=32,
        rank=0,
    )

    assert len(aligned) <= 156


def test_base_n_samples_per_subset_global_flag_controls_division() -> None:
    from retracker.training.unified_data_module import UnifiedDataModule

    dm = UnifiedDataModule(
        unified_config={
            "training_tasks": ["tracking"],
            "n_samples_per_subset": 5000,
            "n_samples_per_subset_tracking": 5000,
            "task_n_samples_overrides_are_global": False,
            "n_samples_per_subset_is_global": True,
            "batch_size": 1,
            "num_workers": 0,
        },
        tracking_config={"dataset": {"dataset_name": ["dummy"], "s": 4, "n_per_image": 8}},
    )

    assert dm._to_local_subset_samples(
        5000,
        world_size=24,
        treat_as_global=dm.n_samples_per_subset_is_global,
    ) == 208
