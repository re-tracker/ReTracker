"""Builder for tracking/video datasets.

Keep imports lazy: many datasets have optional heavyweight dependencies. This
module should be importable as long as the *training stack* is installed.
"""

from __future__ import annotations

from typing import Any, List, Optional

from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset

from retracker.utils.rich_utils import CONSOLE


class _SizedDatasetAdapter(Dataset):
    """Adapter for datasets that are valid but do not implement __len__."""

    def __init__(self, dataset: Dataset, length: int) -> None:
        self.dataset = dataset
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        return self.dataset[index]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.dataset, name)


def _try_lazy_init_dataset(ds: Dataset) -> None:
    for method_name in (
        "ensure_initialized",
        "_ensure_initialized",
        "lazy_init",
        "_lazy_init",
        "initialize",
        "_initialize",
        "setup",
        "build",
        "_build",
    ):
        method = getattr(ds, method_name, None)
        if callable(method):
            try:
                method()
            except TypeError:
                # Some setup methods require args (e.g., setup(stage)). Ignore.
                pass
            except Exception:
                pass


def _extract_dataset_length(ds: Dataset) -> Optional[int]:
    try:
        length = int(len(ds))
        if length > 0:
            return length
    except Exception:
        pass

    for name in (
        "length",
        "dataset_length",
        "num_samples",
        "num_examples",
        "size",
        "n_samples",
    ):
        value = getattr(ds, name, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if isinstance(value, int) and value > 0:
            return value

    for name in ("dataset", "_dataset", "tf_dataset", "data"):
        inner = getattr(ds, name, None)
        if inner is None:
            continue
        try:
            length = int(len(inner))
            if length > 0:
                return length
        except Exception:
            continue

    return None


def _dataset_length_hint(config: DictConfig, dataset_name: str) -> Optional[int]:
    key_map = {
        "panning_movie": ["panning_movie_length_hint", "length_hint_k", "length_hint"],
        "pointodyssey": ["pointodyssey_length_hint", "length_hint_p", "length_hint"],
        "flyingthings": ["flyingthings_length_hint", "length_hint_ft", "length_hint"],
        "kubrics": ["kubrics_length_hint", "length_hint_m", "length_hint"],
        "cotracker3_kubric": ["c3k_length_hint", "length_hint_c3k", "length_hint"],
        "k_epic": ["k_epic_length_hint", "length_hint_e", "length_hint"],
    }
    for key in key_map.get(dataset_name, ["length_hint"]):
        value = config.get(key, None)
        if value is None:
            continue
        try:
            hint = int(value)
        except Exception:
            continue
        if hint > 0:
            return hint
    return None


def _coerce_sized_dataset(
    ds: Optional[Dataset],
    dataset_name: str,
    length_hint: Optional[int],
) -> Optional[Dataset]:
    """Ensure dataset is sized for ConcatDataset/Sampler usage."""
    if ds is None:
        return None

    length = _extract_dataset_length(ds)
    if length is not None:
        return ds

    _try_lazy_init_dataset(ds)
    length = _extract_dataset_length(ds)
    if length is not None:
        return ds

    if isinstance(length_hint, int) and length_hint > 0:
        CONSOLE.print(
            f"[yellow]{dataset_name} has no __len__; using length_hint={length_hint}[/yellow]"
        )
        return _SizedDatasetAdapter(ds, length_hint)

    CONSOLE.print(
        f"[yellow]{dataset_name} dataset has no usable length; skip it or set a length hint[/yellow]"
    )
    return None


def build_tracking_datasets(
    config: DictConfig,
    mode: str = "train",
    rank: int = 0,
    world_size: int = 1,
) -> List[Dataset]:
    """
    Build tracking/video datasets based on configuration.

    Args:
        config: Dataset configuration (video_config.dataset section)
        mode: 'train' or 'val'
        rank: Global rank for distributed training
        world_size: Total number of processes

    Returns:
        List of Dataset objects
    """
    datasets = []

    # Handle both list and single string for dataset_name
    dataset_names = config.get("dataset_name", [])
    if isinstance(dataset_names, (ListConfig, list, tuple)):
        dataset_names = list(dataset_names)  # Convert to Python list
    else:
        dataset_names = [dataset_names]

    dataset_names = [name for name in dataset_names if name is not None]
    if len(dataset_names) == 0:
        CONSOLE.print("[yellow]No tracking dataset_name configured; skipping tracking datasets.[/yellow]")
        return []

    for dataset_name in dataset_names:
        dataset_name_lower = str(dataset_name).lower()
        length_hint = _dataset_length_hint(config, dataset_name_lower)

        if dataset_name_lower == "dummy":
            ds = _build_dummy(config, mode, rank, world_size)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)

        elif dataset_name_lower == "flyingthings":
            ds = _build_flyingthings(config, mode, rank, world_size)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)

        elif dataset_name_lower == "panning_movie":
            ds = _build_panning_movie(config, mode)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)

        elif dataset_name_lower == "kubrics":
            ds = _build_kubrics(config, mode)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)

        elif dataset_name_lower == "pointodyssey":
            ds = _build_pointodyssey(config, mode, rank, world_size)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)

        elif dataset_name_lower == "cotracker3_kubric":
            ds = _build_cotracker3_kubric(config, mode)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)

        elif dataset_name_lower == "k_epic":
            ds = _build_k_epic(config, mode)
            ds = _coerce_sized_dataset(ds, dataset_name_lower, length_hint)
            if ds is not None:
                datasets.append(ds)
        else:
            CONSOLE.print(f"[yellow]Unknown tracking dataset: {dataset_name}[/yellow]")

    CONSOLE.print(
        f"[dim][rank:{rank}] Built {len(datasets)} tracking dataset(s): {dataset_names}[/dim]"
    )
    return datasets


def _build_dummy(config: DictConfig, mode: str, rank: int, world_size: int) -> Optional[Dataset]:
    """Build a synthetic dataset for smoke tests."""
    _ = mode, rank, world_size
    from retracker.data.datasets.dummy_tracking import DummyTrackingDataset

    # Reuse common config fields when present.
    seq_len = int(config.get("s", config.get("s_p", 8)))
    n_points = int(config.get("n_per_image", config.get("n_per_image_p", 128)))
    crop = config.get("crop_size", [64, 64])
    h, w = int(crop[0]), int(crop[1])

    return DummyTrackingDataset(
        length=64,
        sequence_length=seq_len,
        num_points=n_points,
        image_size=(h, w),
        channels=3,
        seed=int(config.get("seed", 0)),
    )


def _build_flyingthings(config: DictConfig, mode: str, rank: int, world_size: int) -> Optional[Dataset]:
    """Build FlyingThings dataset."""
    try:
        from retracker.data.datasets.flyingthings import FlyingThingsDataset

        # Default policy: avoid using the official TEST split as validation.
        # If users explicitly want that behavior, set `use_test_split_for_val=true`.
        use_test_split_for_val = bool(config.get("use_test_split_for_val", False))
        if mode == "train":
            dset = "TRAIN"
        else:
            dset = "TEST" if use_test_split_for_val else "TRAIN"
        return FlyingThingsDataset(
            dataset_location=config.data_root,
            dset=dset,
            subset=config.subset,
            mode=config.get("mode", "videos"),
            use_augs=config.use_augs,
            N=config.n_per_image,
            S_load=config.s_frames,
            S=config.s,
            crop_size=config.crop_size,
            version=config.version,
            occ_version=config.occ_version,
            force_twice_vis=config.force_twice_vis,
            force_last_vis=config.force_last_vis,
            force_all_inb=config.force_all_inb,
            max_occ=config.max_occ,
            global_rank=rank,
            world_size=world_size,
            real_batch_size=config.get("real_batch_size", 1),
        )
    except (ModuleNotFoundError, NotImplementedError) as exc:
        CONSOLE.print(f"[yellow]flyingthings dataset unavailable: {exc}[/yellow]")
        return None


def _build_panning_movie(config: DictConfig, mode: str) -> Optional[Dataset]:
    """Build Panning Movie (KubricData) dataset."""
    try:
        from retracker.data.datasets.kubric_movie import KubricData
    except (ModuleNotFoundError, ImportError):
        CONSOLE.print(
            "[yellow]KubricData not available. Install TensorFlow + TFDS to enable panning_movie.[/yellow]"
        )
        return None

    subset = (
        config.get("subset_k", config.get("subset", "train[:99%]"))
        if mode == "train"
        else config.get("subset_k_val", config.get("subset_val", "train[:1%]"))
    )
    n_per_image_k = int(config.get("n_per_image_k", config.get("n_per_image", 128)))
    s_k = int(config.get("s_k", config.get("s", 24)))
    s_frames_k = int(config.get("s_frames_k", config.get("s_frames", s_k)))
    data_root_k = config.get("data_root_k", config.get("data_root", ""))
    if not data_root_k:
        CONSOLE.print(
            "[yellow]panning_movie dataset unavailable: missing data_root_k/data_root path[/yellow]"
        )
        return None

    try:
        return KubricData(
            data_dir=data_root_k,
            batch_size=1,  # Batch size is handled by DataLoader
            S=s_k,
            S_load=s_frames_k,
            N=n_per_image_k,
            crop_size=config.get("crop_size", [512, 512]),
            subset=subset,
        )
    except (ModuleNotFoundError, ImportError, NotImplementedError) as exc:
        CONSOLE.print(f"[yellow]panning_movie dataset unavailable: {exc}[/yellow]")
        return None


def _build_kubrics(config: DictConfig, mode: str) -> Optional[Dataset]:
    """Build Kubrics (MOViE) dataset."""
    try:
        from retracker.data.datasets.movi_e import MOViEDataset

        split = "train" if mode == "train" else "val"
        return MOViEDataset(
            config.data_root_m,
            split,
            config.subset_m,
            config.use_augs_m,
            config.n_per_image_m,
            config.s_frames_m,
            config.s_m,
            config.crop_size,
            real_batch_size=config.get("real_batch_size", 1),
        )
    except (ModuleNotFoundError, NotImplementedError) as exc:
        CONSOLE.print(f"[yellow]kubrics dataset unavailable: {exc}[/yellow]")
        return None


def _build_pointodyssey(config: DictConfig, mode: str, rank: int, world_size: int) -> Optional[Dataset]:
    """Build PointOdyssey dataset."""
    from retracker.data.datasets.pointodyssey import PointOdysseyDataset

    dset = "train" if mode == "train" else "val"
    subset = (
        config.get("subset_p", config.get("subset", "sample"))
        if mode == "train"
        else config.get("subset_p_val", config.get("subset_val", "sample"))
    )
    use_augs_p = bool(config.get("use_augs_p", config.get("use_augs", False)))
    n_per_image_p = int(config.get("n_per_image_p", config.get("n_per_image", 128)))
    s_p = int(config.get("s_p", config.get("s", 8)))
    data_root_p = config.get("data_root_p", config.get("data_root", ""))

    # Support both shared and dataset-specific knobs.
    videos_per_scene = int(config.get("videos_per_scene_p", config.get("videos_per_scene", 20)))
    anno_cache_size = int(config.get("anno_cache_size_p", config.get("anno_cache_size", 0)))
    seed = int(config.get("seed_p", config.get("seed", 42)))

    return PointOdysseyDataset(
        dataset_location=data_root_p,
        dset=dset,
        mode=config.get("mode", "videos"),
        use_augs=use_augs_p,
        N=n_per_image_p,
        S=s_p,
        crop_size=config.crop_size,
        subset=subset,
        global_rank=rank,
        world_size=world_size,
        real_batch_size=config.get("real_batch_size", 1),
        videos_per_scene=videos_per_scene,
        anno_cache_size=anno_cache_size,
        seed=seed,
    )


def _build_cotracker3_kubric(config: DictConfig, mode: str) -> Optional[Dataset]:
    """Build CoTracker3 Kubric dataset."""
    try:
        from retracker.data.datasets.kubric_movif_dataset import KubricMovifDataset

        split = "train" if mode == "train" else "val"
        data_root_c3k = config.get("data_root_c3k", config.get("data_root", ""))
        seq_len_c3k = int(config.get("S_c3k", config.get("s", 24)))
        traj_per_sample_c3k = int(config.get("N_per_image_c3k", config.get("n_per_image", 128)))
        return KubricMovifDataset(
            data_root=data_root_c3k,
            crop_size=config.crop_size,
            seq_len=seq_len_c3k,
            traj_per_sample=traj_per_sample_c3k,
            split=split,
        )
    except (ModuleNotFoundError, NotImplementedError) as exc:
        CONSOLE.print(f"[yellow]cotracker3_kubric dataset unavailable: {exc}[/yellow]")
        return None


def _build_k_epic(config: DictConfig, mode: str) -> Optional[Dataset]:
    """Build K-EPIC dataset."""
    try:
        from retracker.data.datasets.cotracker_movie import KubricMovifEpicDataset

        split = "train" if mode == "train" else "val"
        traj_per_sample = int(config.get("n_per_image_e", config.get("n_per_image", 128)))
        data_root_e = config.get("data_root_e", config.get("data_root", ""))
        seq_len_e = int(config.get("s_e", config.get("s", 24)))
        return KubricMovifEpicDataset(
            data_root=data_root_e,
            crop_size=config.crop_size,
            seq_len=seq_len_e,
            traj_per_sample=traj_per_sample,
            split=split,
        )
    except (ModuleNotFoundError, NotImplementedError) as exc:
        CONSOLE.print(f"[yellow]k_epic dataset unavailable: {exc}[/yellow]")
        return None
