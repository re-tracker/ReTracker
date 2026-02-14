"""Unified DataModule for both matching and tracking tasks.

This module provides a single LightningDataModule that can handle:
- Matching datasets (MegaDepth, ScanNet)
- Tracking datasets (FlyingThings, PointOdyssey, Kubrics, etc.)
- Mixed training with both task types

Usage:
    data_module = UnifiedDataModule(config)
    trainer.fit(model, data_module)

Sample Ratio Configuration:
    The final sample_ratio for each dataset is computed as:
        final_ratio = task_ratio * dataset_ratio

    Where:
    - task_ratio: Weight for the task type (matching/tracking), from unified_config.task_ratios
    - dataset_ratio: Weight for individual dataset within its task type

    Example config:
        unified_config:
            task_ratios:
                matching: 0.3
                tracking: 0.7

        video_config:
            dataset_ratios:  # Per-dataset weights (will be normalized)
                panning_movie: 1.0
                pointodyssey: 0.5
"""
import math
import os
import torch
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from typing import Dict, Any, Iterable, List, Optional, Union
from omegaconf import DictConfig, OmegaConf, ListConfig
import lightning.pytorch as pl
from torch import distributed as dist

from retracker.data.datasets.unified_dataset.dataclasses_utils import unified_matching_tracking_dataset
from retracker.data.datasets.sampler import TaskSynchronizedBatchSampler
from retracker.training.dataset_builders import build_tracking_datasets, build_matching_datasets
from retracker.utils.rich_utils import CONSOLE


class UnifiedDatasetWrapper(Dataset):
    """
    Wrapper that unifies output format for any sequential vision dataset.
    Handles both matching (image pairs) and tracking (video sequences) data.
    """

    def __init__(
        self,
        original_dataset: Dataset,
        config: Union[DictConfig, Dict],
        sample_ratio: float = 1.0,
        task_type: str = 'tracking',
        dataset_name: str = 'unknown',
    ):
        """
        Args:
            original_dataset: The underlying dataset
            config: Configuration for data processing
            sample_ratio: Sampling ratio for this dataset (already computed as task_ratio * dataset_ratio)
            task_type: 'matching' or 'tracking'
            dataset_name: Name of the dataset for logging
        """
        self.original_dataset = original_dataset
        self.config = config if isinstance(config, DictConfig) else OmegaConf.create(config)
        self.task_type = task_type
        self.dataset_name = dataset_name
        self.sample_ratio = sample_ratio

    def __len__(self) -> int:
        try:
            length = int(len(self.original_dataset))  # type: ignore[arg-type]
            if length > 0:
                return length
        except Exception:
            pass

        for attr in (
            "dataset_length",
            "length",
            "num_samples",
            "num_examples",
            "size",
            "n_samples",
        ):
            value = getattr(self.original_dataset, attr, None)
            if callable(value):
                try:
                    value = value()
                except Exception:
                    value = None
            if isinstance(value, int) and value > 0:
                return value

        raise TypeError(
            f"Dataset {type(self.original_dataset).__name__} has no valid __len__ or length attribute"
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        raw_data = self.original_dataset[index]
        unified_data = unified_matching_tracking_dataset(raw_data, self.config)
        unified_data['task_type'] = self.task_type
        return unified_data


def unified_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for unified data batches.

    Handles homogeneous batches where all items come from the same task type.
    The TaskSynchronizedBatchSampler ensures this property.

    For safety, we only collate keys that exist in ALL items (intersection).
    """
    if len(batch) == 0:
        return {}

    # Find keys that exist in ALL items (intersection)
    common_keys = set(batch[0].keys())
    for item in batch[1:]:
        common_keys &= set(item.keys())

    collated = {}
    for key in common_keys:
        items = [item[key] for item in batch]

        if isinstance(items[0], torch.Tensor):
            try:
                collated[key] = torch.stack(items, dim=0)
            except RuntimeError:
                # Shapes don't match, keep as list
                collated[key] = items
        else:
            # Non-tensor data (strings, metadata, etc.)
            collated[key] = items

    # UnifiedDatasetWrapper already injects `task_type` per sample. Only fall back
    # to heuristics for manually constructed batches that lack the key.
    if "task_type" not in collated:
        if "image0" in batch[0] and "image1" in batch[0]:
            collated["task_type"] = ["matching"] * len(batch)
        elif "images" in batch[0] and isinstance(batch[0]["images"], torch.Tensor):
            # Typical matching datasets have T=2, while tracking datasets have T>2.
            task = "matching" if int(batch[0]["images"].shape[0]) == 2 else "tracking"
            collated["task_type"] = [task] * len(batch)
        else:
            collated["task_type"] = ["tracking"] * len(batch)

    return collated


class UnifiedDataModule(pl.LightningDataModule):
    """
    Unified DataModule for matching and tracking tasks.

    This replaces the previous design of separate VideoDataModule and
    MultiSceneDataModule combined by SequencialDataModule.

    Config structure:
        unified_config:
            training_tasks: ['matching', 'tracking']  # Which tasks to include
            batch_size: 8
            num_workers: 8
            pin_memory: true
            n_samples_per_subset: 25
            data_sampler: 'scene_balance'
            seed: 42

            # Task-level sampling ratios (optional)
            # Controls the proportion of samples from each task type
            task_ratios:
                matching: 0.3   # 30% of samples from matching
                tracking: 0.7   # 70% of samples from tracking

        tracking_config/video_config:
            # Per-dataset sampling ratios (optional)
            # Controls the proportion within tracking datasets
            dataset_ratios:
                panning_movie: 1.0
                pointodyssey: 0.5
                flyingthings: 0.3
            dataset:
                dataset_name: ['panning_movie', 'pointodyssey']
                # ... tracking-specific configs

        matching_config:
            # Per-dataset sampling ratios (optional)
            dataset_ratios:
                MegaDepth: 1.0
                ScanNet: 0.5
            DATASET:
                TRAIN_DATA_SOURCE: ['MegaDepth']
                # ... matching-specific configs
    """

    def __init__(
        self,
        unified_config: Dict[str, Any],
        tracking_config: Optional[Dict[str, Any]] = None,
        matching_config: Optional[Dict[str, Any]] = None,
        # Backward compatibility: accept video_config as alias for tracking_config
        video_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        # Backward compatibility: use video_config if tracking_config is not provided
        if tracking_config is None and video_config is not None:
            tracking_config = video_config

        # Convert to OmegaConf for dot notation access
        self.unified_config = OmegaConf.create(unified_config) if not isinstance(unified_config, DictConfig) else unified_config
        self.tracking_config = OmegaConf.create(tracking_config) if tracking_config and not isinstance(tracking_config, DictConfig) else tracking_config
        self.matching_config = OmegaConf.create(matching_config) if matching_config and not isinstance(matching_config, DictConfig) else matching_config

        # Extract common parameters
        self.training_tasks = self._to_list(self.unified_config.get('training_tasks', ['tracking']))
        self.batch_size = self.unified_config.get('batch_size', 1)
        self.num_workers = self.unified_config.get('num_workers', 4)
        self.pin_memory = self.unified_config.get('pin_memory', True)
        self.persistent_workers = bool(
            self.unified_config.get("persistent_workers", int(self.num_workers) > 0)
        )
        self.prefetch_factor = int(self.unified_config.get("prefetch_factor", 2))
        self.drop_last = bool(self.unified_config.get("drop_last", True))
        self.n_samples_per_subset = self.unified_config.get('n_samples_per_subset', 25)
        self.n_samples_per_subset_tracking = self.unified_config.get(
            'n_samples_per_subset_tracking', None
        )
        self.n_samples_per_subset_matching = self.unified_config.get(
            'n_samples_per_subset_matching', None
        )
        self.n_samples_per_subset_is_global = bool(
            self.unified_config.get("n_samples_per_subset_is_global", False)
        )
        self.task_n_samples_overrides_are_global = bool(
            self.unified_config.get("task_n_samples_overrides_are_global", False)
        )
        self.n_samples_per_subset_tracking_is_global = bool(
            self.unified_config.get(
                "n_samples_per_subset_tracking_is_global",
                self.task_n_samples_overrides_are_global,
            )
        )
        self.n_samples_per_subset_matching_is_global = bool(
            self.unified_config.get(
                "n_samples_per_subset_matching_is_global",
                self.task_n_samples_overrides_are_global,
            )
        )
        self.auto_align_matching_to_tracking_steps = bool(
            self.unified_config.get("auto_align_matching_to_tracking_steps", False)
        )
        self.matching_to_tracking_step_ratio = max(
            0.0,
            float(self.unified_config.get("matching_to_tracking_step_ratio", 1.0)),
        )
        self.data_sampler = self.unified_config.get('data_sampler', 'scene_balance')
        self.seed = self.unified_config.get('seed', 42)
        self.use_dummy_val = bool(self.unified_config.get("use_dummy_val", False))
        self.dummy_val_length = int(self.unified_config.get("dummy_val_length", 8))
        self.dummy_val_seq_len = int(self.unified_config.get("dummy_val_seq_len", 8))
        self.dummy_val_num_points = int(self.unified_config.get("dummy_val_num_points", 64))
        self.dummy_val_crop_size = self.unified_config.get("dummy_val_crop_size", [256, 256])

        # Task-level ratios (defaults to equal weight if not specified)
        task_ratios_cfg = self.unified_config.get('task_ratios', {})
        self.task_ratios = {
            'matching': task_ratios_cfg.get('matching', 1.0),
            'tracking': task_ratios_cfg.get('tracking', 1.0),
        }

        # Sampler settings
        self.subset_replacement = self.unified_config.get('subset_replacement', True)
        self.shuffle = self.unified_config.get('shuffle', True)
        self.repeat = self.unified_config.get('repeat', 1)

        # DataLoader params
        self.train_loader_params = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'pin_memory': self.pin_memory,
        }

        # State
        self.train_dataset = None
        self.val_dataset = None
        self._train_batch_sampler = None
        self._setup_dist_signature: Optional[tuple[int, int]] = None

    @staticmethod
    def _worker_init_fn(worker_id: int) -> None:
        # Keep per-worker RNGs deterministic (covers datasets that use numpy/random).
        import os
        import random

        import numpy as np
        import torch

        seed = int(torch.initial_seed()) % (2**32)
        random.seed(seed + worker_id)
        np.random.seed(seed + worker_id)

        # Avoid CPU thread oversubscription (DataLoader workers × OpenMP threads).
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        # Avoid OpenCV internal thread oversubscription in multi-worker loading.
        try:
            import cv2  # type: ignore

            cv2.setNumThreads(0)
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass

    @staticmethod
    def _to_list(value):
        """Convert OmegaConf ListConfig or single value to Python list."""
        if isinstance(value, (ListConfig, list, tuple)):
            return list(value)
        return [value]

    @staticmethod
    def _infer_num_devices(trainer: Any) -> int:
        """Best-effort parse of trainer devices when distributed is not initialized."""
        try:
            num_devices = int(getattr(trainer, "num_devices", 0) or 0)
            if num_devices > 0:
                return num_devices
        except Exception:
            pass

        devices = getattr(trainer, "devices", None)
        if isinstance(devices, int):
            return max(1, int(devices))
        if isinstance(devices, (list, tuple, set)):
            return max(1, len(devices))
        return 1

    def _resolve_rank_world_size(self) -> tuple[int, int]:
        """Resolve rank/world_size robustly across setup and dataloader stages."""
        if dist.is_available() and dist.is_initialized():
            try:
                return max(1, int(dist.get_world_size())), max(0, int(dist.get_rank()))
            except Exception:
                pass

        rank = 0
        world_size = 1
        if self.trainer is not None:
            try:
                rank = max(0, int(getattr(self.trainer, "global_rank", 0) or 0))
            except Exception:
                rank = 0

            candidates = [
                getattr(self.trainer, "world_size", None),
                getattr(getattr(self.trainer, "strategy", None), "world_size", None),
                getattr(getattr(self.trainer, "strategy", None), "num_processes", None),
            ]
            for candidate in candidates:
                try:
                    value = int(candidate)
                except Exception:
                    continue
                if value > world_size:
                    world_size = value

            if world_size <= 1:
                try:
                    num_nodes = max(1, int(getattr(self.trainer, "num_nodes", 1) or 1))
                except Exception:
                    num_nodes = 1
                world_size = max(world_size, num_nodes * self._infer_num_devices(self.trainer))

        return max(1, int(world_size)), max(0, int(rank))

    @staticmethod
    def _iter_base_datasets(dataset: Dataset) -> Iterable[Dataset]:
        """Yield leaf datasets by unwrapping common wrapper containers."""
        if isinstance(dataset, ConcatDataset):
            for ds in dataset.datasets:
                yield from UnifiedDataModule._iter_base_datasets(ds)
            return

        if isinstance(dataset, UnifiedDatasetWrapper):
            yield from UnifiedDataModule._iter_base_datasets(dataset.original_dataset)
            return

        inner = getattr(dataset, "dataset", None)
        if isinstance(inner, Dataset) and inner is not dataset:
            yield from UnifiedDataModule._iter_base_datasets(inner)
            return

        yield dataset

    @staticmethod
    def _is_tensorflow_dataset(dataset: Dataset) -> bool:
        module_name = getattr(dataset.__class__, "__module__", "").lower()
        class_name = dataset.__class__.__name__.lower()
        if "kubric_movie" in module_name or "kubricdata" in class_name:
            return True
        if getattr(dataset, "uses_tensorflow", False):
            return True
        return False

    def _dataset_uses_tensorflow(self, dataset: Optional[Dataset]) -> bool:
        if dataset is None:
            return False
        for ds in self._iter_base_datasets(dataset):
            if self._is_tensorflow_dataset(ds):
                return True
        return False

    def _resolve_multiprocessing_context(self) -> Optional[str]:
        """Return an override multiprocessing context when explicitly set."""
        override = os.getenv("RETRACKER_DATALOADER_CONTEXT")
        if override:
            return override
        return None

    def prepare_data(self):
        """Download or prepare data (called only on rank 0)."""
        pass  # Data is assumed to be already available

    def _get_dataset_ratios(self, config: DictConfig, task_type: str) -> Dict[str, float]:
        """
        Get per-dataset ratios from config.

        Args:
            config: tracking_config or matching_config
            task_type: 'tracking' or 'matching'

        Returns:
            Dict mapping dataset_name -> ratio
        """
        if config is None:
            return {}

        # Try to get dataset_ratios from config
        ratios = config.get('dataset_ratios', {})
        if ratios:
            return dict(ratios)

        # Fallback: try to get from DATASET.TRAIN_DATA_SAMPLE_RATIO for matching
        if task_type == 'matching' and 'DATASET' in config:
            dataset_cfg = config.DATASET
            sources = self._to_list(dataset_cfg.get('TRAIN_DATA_SOURCE', []))
            sample_ratios = self._to_list(dataset_cfg.get('TRAIN_DATA_SAMPLE_RATIO', [1.0]))

            ratios = {}
            for i, src in enumerate(sources):
                ratio = sample_ratios[i] if i < len(sample_ratios) else 1.0
                ratios[str(src).lower()] = ratio
            return ratios

        return {}

    def _get_dataset_name(self, dataset: Dataset, index: int, dataset_names: List[str]) -> str:
        """Try to determine the dataset name."""
        # If we have a list of dataset names from config, use index
        if index < len(dataset_names):
            return str(dataset_names[index]).lower()

        # Try to get name from dataset class
        class_name = dataset.__class__.__name__.lower()

        # Common mappings
        name_mapping = {
            'kubricdata': 'panning_movie',
            'moviedataset': 'kubrics',
            'flyingthingsdataset': 'flyingthings',
            'pointodysseydataset': 'pointodyssey',
            'kubricmovifdataset': 'cotracker3_kubric',
            'kubricmovifepic': 'k_epic',
            'megadepthdataset': 'megadepth',
        }

        for key, value in name_mapping.items():
            if key in class_name:
                return value

        return f'dataset_{index}'

    def _build_dummy_val_dataset(self) -> UnifiedDatasetWrapper:
        from retracker.data.datasets.dummy_tracking import DummyTrackingDataset

        tracking_cfg = None
        if self.tracking_config is not None:
            tracking_cfg = self.tracking_config.dataset

        seq_len = self.dummy_val_seq_len
        num_points = self.dummy_val_num_points
        crop_size = self.dummy_val_crop_size
        if tracking_cfg is not None:
            seq_len = int(tracking_cfg.get("s_p", tracking_cfg.get("s", seq_len)))
            num_points = int(
                tracking_cfg.get("n_per_image_p", tracking_cfg.get("n_per_image", num_points))
            )
            crop_size = tracking_cfg.get("crop_size", crop_size)

        if isinstance(crop_size, (ListConfig, list, tuple)) and len(crop_size) >= 2:
            h, w = int(crop_size[0]), int(crop_size[1])
        else:
            h, w = int(self.dummy_val_crop_size[0]), int(self.dummy_val_crop_size[1])

        dummy = DummyTrackingDataset(
            length=max(1, int(self.dummy_val_length)),
            sequence_length=max(2, int(seq_len)),
            num_points=max(1, int(num_points)),
            image_size=(h, w),
            channels=3,
            seed=int(self.seed),
        )

        wrapper_cfg = self.tracking_config or self.matching_config or {}
        return UnifiedDatasetWrapper(
            dummy,
            wrapper_cfg,
            sample_ratio=1.0,
            task_type="tracking",
            dataset_name="dummy_val",
        )

    def _to_local_subset_samples(
        self,
        samples: int | None,
        world_size: int,
        *,
        treat_as_global: Optional[bool] = None,
    ) -> int | None:
        """Convert configured subset samples to per-rank samples.

        If `treat_as_global=True`, we divide by world_size.
        If `treat_as_global=False`, we keep the configured value unchanged.
        """
        if samples is None:
            return None
        value = int(samples)
        if treat_as_global is None:
            treat_as_global = self.task_n_samples_overrides_are_global
        if bool(treat_as_global):
            value = value // max(1, int(world_size))
        return max(1, int(value))

    def _task_subset_override_is_global(self, task_type: str) -> bool:
        """Whether a task-specific n_samples_per_subset override is global."""
        task = str(task_type).lower()
        if task == "tracking":
            return bool(self.n_samples_per_subset_tracking_is_global)
        if task == "matching":
            return bool(self.n_samples_per_subset_matching_is_global)
        return bool(self.task_n_samples_overrides_are_global)

    @staticmethod
    def _safe_int(value: Any, default: int) -> int:
        try:
            parsed = int(value)
        except Exception:
            parsed = int(default)
        return max(1, int(parsed))

    def _effective_subset_samples_for_dataset(self, dataset: Dataset, default_samples: int) -> int:
        override = getattr(dataset, "n_samples_per_subset_override", None)
        if override is None:
            return self._safe_int(default_samples, 1)
        return self._safe_int(override, default_samples)

    def _estimate_dataset_batches(self, dataset: Dataset, default_subset_samples: int) -> int:
        ratio = float(getattr(dataset, "sample_ratio", 1.0))
        if ratio <= 0:
            return 0
        base_n = self._effective_subset_samples_for_dataset(dataset, default_subset_samples)
        n_samples = int(ratio * base_n)
        if n_samples <= 0:
            return 0
        return int(n_samples // max(1, int(self.batch_size)))

    def _estimate_task_batches(
        self,
        datasets: List[UnifiedDatasetWrapper],
        default_subset_samples: int,
    ) -> int:
        total = 0
        for dataset in datasets:
            total += self._estimate_dataset_batches(dataset, default_subset_samples)
        return int(total)

    def _align_matching_budget_to_tracking(
        self,
        matching_datasets: List[UnifiedDatasetWrapper],
        tracking_datasets: List[UnifiedDatasetWrapper],
        *,
        world_size: int,
        rank: int,
    ) -> List[UnifiedDatasetWrapper]:
        """Adaptively reduce matching batches to align with tracking batches."""
        if not self.auto_align_matching_to_tracking_steps:
            return matching_datasets
        if not matching_datasets or not tracking_datasets:
            return matching_datasets

        local_default_n_samples = self._to_local_subset_samples(
            int(self.n_samples_per_subset),
            world_size,
            treat_as_global=self.n_samples_per_subset_is_global,
        )
        if local_default_n_samples is None or local_default_n_samples < 1:
            local_default_n_samples = 1

        tracking_batches = self._estimate_task_batches(
            tracking_datasets,
            default_subset_samples=local_default_n_samples,
        )
        matching_batches = self._estimate_task_batches(
            matching_datasets,
            default_subset_samples=local_default_n_samples,
        )

        if tracking_batches <= 0 or matching_batches <= 0:
            return matching_datasets

        target_matching_batches = max(
            1,
            int(round(float(tracking_batches) * float(self.matching_to_tracking_step_ratio))),
        )
        if matching_batches <= target_matching_batches:
            if rank == 0:
                CONSOLE.print(
                    "[dim]Auto-align skipped: "
                    f"matching_batches={matching_batches} <= "
                    f"target={target_matching_batches} (tracking_batches={tracking_batches})[/dim]"
                )
            return matching_datasets

        capped_count = 0
        for dataset in matching_datasets:
            current_batches = self._estimate_dataset_batches(dataset, local_default_n_samples)
            if current_batches <= 1:
                continue
            ratio = float(getattr(dataset, "sample_ratio", 1.0))
            if ratio <= 0:
                continue
            samples_for_one_batch = int(
                math.ceil(float(max(1, int(self.batch_size))) / float(ratio))
            )
            current_samples = self._effective_subset_samples_for_dataset(
                dataset,
                local_default_n_samples,
            )
            capped_samples = max(1, min(current_samples, samples_for_one_batch))
            if capped_samples < current_samples:
                dataset.n_samples_per_subset_override = capped_samples
                capped_count += 1

        matching_batches = self._estimate_task_batches(
            matching_datasets,
            default_subset_samples=local_default_n_samples,
        )
        if matching_batches <= target_matching_batches:
            if rank == 0:
                CONSOLE.print(
                    "[green]Auto-aligned matching via per-scene cap: "
                    f"tracking={tracking_batches}, matching={matching_batches}, "
                    f"target={target_matching_batches}, capped={capped_count} datasets[/green]"
                )
            return matching_datasets

        order_gen = torch.Generator()
        order_gen.manual_seed(int(self.seed))
        shuffled_indices = torch.randperm(
            len(matching_datasets),
            generator=order_gen,
            dtype=torch.int64,
        ).tolist()

        selected: List[UnifiedDatasetWrapper] = []
        selected_batches = 0
        for index in shuffled_indices:
            dataset = matching_datasets[int(index)]
            ds_batches = self._estimate_dataset_batches(dataset, local_default_n_samples)
            if ds_batches <= 0:
                continue
            if selected_batches + ds_batches > target_matching_batches:
                continue
            selected.append(dataset)
            selected_batches += ds_batches
            if selected_batches >= target_matching_batches:
                break

        if not selected:
            fallback = min(
                matching_datasets,
                key=lambda ds: self._estimate_dataset_batches(ds, local_default_n_samples),
            )
            selected = [fallback]
            selected_batches = self._estimate_dataset_batches(
                fallback,
                local_default_n_samples,
            )

        if rank == 0:
            CONSOLE.print(
                "[green]Auto-aligned matching by pruning scenes: "
                f"tracking={tracking_batches}, matching_before={matching_batches}, "
                f"matching_after={selected_batches}, target={target_matching_batches}, "
                f"kept={len(selected)}/{len(matching_datasets)}[/green]"
            )

        return selected

    def setup(self, stage: Optional[str] = None):
        """Setup datasets for training/validation."""
        # Get distributed info
        world_size, rank = self._resolve_rank_world_size()
        dist_sig = (world_size, rank)

        if self.train_dataset is not None and self.val_dataset is not None:
            if self._setup_dist_signature == dist_sig:
                return  # Already set up for this rank/world_size

            CONSOLE.print(
                "[yellow]Rebuilding datasets because distributed signature changed: "
                f"prev={self._setup_dist_signature}, now={dist_sig}[/yellow]"
            )
            self.train_dataset = None
            self.val_dataset = None
            self._train_batch_sampler = None

        CONSOLE.print(
            f"[dim][rank:{rank}] Setting up UnifiedDataModule with tasks: {self.training_tasks}[/dim]"
        )
        CONSOLE.print(f"[dim][rank:{rank}] Task ratios: {self.task_ratios}[/dim]")

        train_datasets = []
        tracking_train_datasets = []
        matching_train_datasets = []
        val_datasets = []
        if self.use_dummy_val and rank == 0:
            CONSOLE.print(
                "[yellow]Using dummy validation dataset (skipping matching/tracking val loads).[/yellow]"
            )

        # Build tracking datasets
        if 'tracking' in self.training_tasks and self.tracking_config is not None:
            tracking_task_ratio = self.task_ratios.get('tracking', 1.0)
            tracking_dataset_ratios = self._get_dataset_ratios(self.tracking_config, 'tracking')

            # Get dataset names from config
            dataset_names = self._to_list(self.tracking_config.dataset.get('dataset_name', []))

            tracking_train = build_tracking_datasets(
                config=self.tracking_config.dataset,
                mode='train',
                rank=rank,
                world_size=world_size,
            )

            # Wrap with unified output format and computed sample_ratios
            for i, ds in enumerate(tracking_train):
                ds_name = self._get_dataset_name(ds, i, dataset_names)
                ds_ratio = tracking_dataset_ratios.get(ds_name, 1.0)
                final_ratio = tracking_task_ratio * ds_ratio

                if rank == 0:
                    CONSOLE.print(
                        f"  Tracking dataset '{ds_name}': "
                        f"task_ratio={tracking_task_ratio:.2f} × "
                        f"ds_ratio={ds_ratio:.2f} = "
                        f"final_ratio={final_ratio:.2f}"
                    )

                wrapped = UnifiedDatasetWrapper(
                    ds, self.tracking_config,
                    sample_ratio=final_ratio,
                    task_type='tracking',
                    dataset_name=ds_name,
                )
                if self.n_samples_per_subset_tracking is not None:
                    try:
                        wrapped.n_samples_per_subset_override = self._to_local_subset_samples(
                            int(self.n_samples_per_subset_tracking),
                            world_size,
                            treat_as_global=self._task_subset_override_is_global("tracking"),
                        )
                    except Exception:
                        pass
                tracking_train_datasets.append(wrapped)

            if not self.use_dummy_val:
                # Validation datasets (use ratio=1.0 for validation)
                tracking_val = build_tracking_datasets(
                    config=self.tracking_config.dataset,
                    mode='val',
                    rank=rank,
                    world_size=world_size,
                )
                for i, ds in enumerate(tracking_val):
                    ds_name = self._get_dataset_name(ds, i, dataset_names)
                    wrapped = UnifiedDatasetWrapper(
                        ds, self.tracking_config,
                        sample_ratio=1.0,
                        task_type='tracking',
                        dataset_name=ds_name,
                    )
                    val_datasets.append(wrapped)

        # Build matching datasets
        if 'matching' in self.training_tasks and self.matching_config is not None:
            matching_task_ratio = self.task_ratios.get('matching', 1.0)
            matching_dataset_ratios = self._get_dataset_ratios(self.matching_config, 'matching')

            # Get dataset names from config
            dataset_names = self._to_list(self.matching_config.DATASET.get('TRAIN_DATA_SOURCE', []))

            matching_train, _ = build_matching_datasets(
                config=self.matching_config,
                mode='train',
                rank=rank,
                world_size=world_size,
                seed=self.seed,
            )

            # Wrap with unified output format and computed sample_ratios
            for i, ds in enumerate(matching_train):
                ds_name = self._get_dataset_name(ds, i, dataset_names)
                ds_ratio = matching_dataset_ratios.get(ds_name, 1.0)
                final_ratio = matching_task_ratio * ds_ratio

                if rank == 0:
                    CONSOLE.print(
                        f"  Matching dataset '{ds_name}': "
                        f"task_ratio={matching_task_ratio:.2f} × "
                        f"ds_ratio={ds_ratio:.2f} = "
                        f"final_ratio={final_ratio:.2f}"
                    )

                wrapped = UnifiedDatasetWrapper(
                    ds, self.matching_config,
                    sample_ratio=final_ratio,
                    task_type='matching',
                    dataset_name=ds_name,
                )
                if self.n_samples_per_subset_matching is not None:
                    try:
                        wrapped.n_samples_per_subset_override = self._to_local_subset_samples(
                            int(self.n_samples_per_subset_matching),
                            world_size,
                            treat_as_global=self._task_subset_override_is_global("matching"),
                        )
                    except Exception:
                        pass
                matching_train_datasets.append(wrapped)

            if not self.use_dummy_val:
                # Validation datasets
                try:
                    matching_val, _ = build_matching_datasets(
                        config=self.matching_config,
                        mode='val',
                        rank=rank,
                        world_size=world_size,
                        seed=self.seed,
                    )
                except FileNotFoundError as exc:
                    # Common failure mode: debug configs point VAL_LIST_PATH at a file that doesn't
                    # exist on a given machine. For `fit`, we can safely fall back to using the
                    # training dataset as validation data (Lightning still expects a val dataloader
                    # unless validation is disabled explicitly).
                    if rank == 0:
                        missing = getattr(exc, "filename", None) or str(exc)
                        CONSOLE.print(
                            "[yellow]Matching validation split not found; skipping val datasets "
                            f"(missing: {missing}).[/yellow]"
                        )
                        CONSOLE.print(
                            "[dim]Tip: if you don't need validation, add "
                            "`--trainer.num_sanity_val_steps=0 --trainer.limit_val_batches=0`. "
                            "Otherwise, set `data.init_args.matching_config.DATASET.VAL_LIST_PATH` "
                            "to an existing list file (e.g. val_list.txt).[/dim]"
                        )
                    matching_val = []
                for i, ds in enumerate(matching_val):
                    ds_name = self._get_dataset_name(ds, i, dataset_names)
                    wrapped = UnifiedDatasetWrapper(
                        ds, self.matching_config,
                        sample_ratio=1.0,
                        task_type='matching',
                        dataset_name=ds_name,
                    )
                    val_datasets.append(wrapped)

        # Merge train datasets, with optional matching-vs-tracking auto-alignment.
        if tracking_train_datasets:
            train_datasets.extend(tracking_train_datasets)

        if matching_train_datasets:
            aligned_matching = self._align_matching_budget_to_tracking(
                matching_train_datasets,
                tracking_train_datasets,
                world_size=world_size,
                rank=rank,
            )
            train_datasets.extend(aligned_matching)

        # Combine all datasets
        if train_datasets:
            self.train_dataset = ConcatDataset(train_datasets)
        else:
            raise ValueError("No training datasets were created. Check your configuration.")

        if self.use_dummy_val:
            dummy_wrapper = self._build_dummy_val_dataset()
            # Wrap in ConcatDataset so validation samplers that expect ConcatDataset work in DDP.
            self.val_dataset = ConcatDataset([dummy_wrapper])
        elif val_datasets:
            self.val_dataset = ConcatDataset(val_datasets)
        else:
            # Use a subset of training data for validation if no val datasets
            CONSOLE.print("[yellow]No validation datasets found, using training data for validation[/yellow]")
            self.val_dataset = self.train_dataset

        CONSOLE.print(
            f"[rank:{rank}] Setup complete. "
            f"Train: {len(self.train_dataset)} samples, "
            f"Val: {len(self.val_dataset)} samples"
        )
        self._setup_dist_signature = dist_sig

    def train_dataloader(self) -> DataLoader:
        """Create training dataloader with task-synchronized batch sampling."""
        world_size, global_rank = self._resolve_rank_world_size()

        # Log re-init (should only happen once per training)
        CONSOLE.print(
            f"[dim][rank:{global_rank}/{world_size}] Creating train dataloader "
            f"(tasks: {self.training_tasks})[/dim]"
        )

        # Calculate local samples per subset.
        local_n_samples = self._to_local_subset_samples(
            int(self.n_samples_per_subset),
            world_size,
            treat_as_global=self.n_samples_per_subset_is_global,
        )
        if local_n_samples is None or local_n_samples < 1:
            local_n_samples = 1

        if global_rank == 0:
            CONSOLE.print(
                f"[dim]Sampler budget: n_samples_per_subset={self.n_samples_per_subset}, "
                f"local_n_samples={local_n_samples}, world_size={world_size}, "
                f"n_samples_per_subset_is_global={self.n_samples_per_subset_is_global}, "
                f"task_overrides_are_global={self.task_n_samples_overrides_are_global}, "
                f"tracking_override_is_global={self.n_samples_per_subset_tracking_is_global}, "
                f"matching_override_is_global={self.n_samples_per_subset_matching_is_global}[/dim]"
            )

        # Ensure consistent seed across all ranks
        safe_seed = int(self.seed) if self.seed is not None else 42

        # Create batch sampler
        batch_sampler = None
        if self.data_sampler == 'scene_balance':
            batch_sampler = TaskSynchronizedBatchSampler(
                data_source=self.train_dataset,
                batch_size=self.batch_size,
                n_samples_per_subset=local_n_samples,
                subset_replacement=self.subset_replacement,
                shuffle=self.shuffle,
                repeat=self.repeat,
                seed=safe_seed,
                rank=global_rank,
                world_size=world_size,
            )
            self._train_batch_sampler = batch_sampler

        # Prepare loader params
        num_workers = int(self.num_workers)
        persistent_workers = self.persistent_workers
        prefetch_factor = self.prefetch_factor
        if self._dataset_uses_tensorflow(self.train_dataset) and num_workers > 0:
            allow_mp = str(os.getenv("RETRACKER_TF_ALLOW_MULTIPROCESS", "0")).lower()
            if allow_mp not in {"1", "true", "yes"}:
                if global_rank == 0:
                    CONSOLE.print(
                        "[yellow]TensorFlow-based dataset detected; forcing num_workers=0 "
                        "(set RETRACKER_TF_ALLOW_MULTIPROCESS=1 to override).[/yellow]"
                    )
                num_workers = 0
                persistent_workers = False

        loader_params = {
            'num_workers': num_workers,
            'pin_memory': self.pin_memory,
        }
        if num_workers > 0:
            loader_params["persistent_workers"] = persistent_workers
            loader_params["prefetch_factor"] = prefetch_factor
            mp_context = self._resolve_multiprocessing_context()
            if mp_context:
                loader_params["multiprocessing_context"] = mp_context
        loader_params["worker_init_fn"] = self._worker_init_fn

        if batch_sampler is not None:
            return DataLoader(
                self.train_dataset,
                collate_fn=unified_collate_fn,
                batch_sampler=batch_sampler,
                **loader_params,
            )
        else:
            loader_params['batch_size'] = self.batch_size
            loader_params["drop_last"] = self.drop_last
            return DataLoader(
                self.train_dataset,
                collate_fn=unified_collate_fn,
                **loader_params,
            )

    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader with task-synchronized batch sampling."""
        world_size, global_rank = self._resolve_rank_world_size()

        # Use fewer samples for validation
        val_n_samples = max(1, 128 // world_size)

        batch_sampler = None
        if self.data_sampler == 'scene_balance':
            batch_sampler = TaskSynchronizedBatchSampler(
                data_source=self.val_dataset,
                batch_size=self.batch_size,
                n_samples_per_subset=val_n_samples,
                subset_replacement=self.subset_replacement,
                shuffle=False,  # No shuffle for validation
                repeat=1,
                seed=self.seed,
                rank=global_rank,
                world_size=world_size,
            )

        num_workers = int(self.num_workers)
        persistent_workers = self.persistent_workers
        prefetch_factor = self.prefetch_factor
        if self._dataset_uses_tensorflow(self.val_dataset) and num_workers > 0:
            allow_mp = str(os.getenv("RETRACKER_TF_ALLOW_MULTIPROCESS", "0")).lower()
            if allow_mp not in {"1", "true", "yes"}:
                if global_rank == 0:
                    CONSOLE.print(
                        "[yellow]TensorFlow-based dataset detected; forcing num_workers=0 "
                        "(set RETRACKER_TF_ALLOW_MULTIPROCESS=1 to override).[/yellow]"
                    )
                num_workers = 0
                persistent_workers = False

        loader_params = {
            'num_workers': num_workers,
            'pin_memory': self.pin_memory,
        }
        if num_workers > 0:
            loader_params["persistent_workers"] = persistent_workers
            loader_params["prefetch_factor"] = prefetch_factor
            mp_context = self._resolve_multiprocessing_context()
            if mp_context:
                loader_params["multiprocessing_context"] = mp_context
        loader_params["worker_init_fn"] = self._worker_init_fn

        if batch_sampler is not None:
            return DataLoader(
                self.val_dataset,
                collate_fn=unified_collate_fn,
                batch_sampler=batch_sampler,
                **loader_params,
            )
        else:
            loader_params['batch_size'] = self.batch_size
            return DataLoader(
                self.val_dataset,
                collate_fn=unified_collate_fn,
                **loader_params,
            )

    def test_dataloader(self) -> DataLoader:
        """Create test dataloader.

        Default behavior: do **not** use a dedicated held-out test split.
        Instead, mirror the validation dataloader for safety.
        """
        CONSOLE.print(
            "[yellow]UnifiedDataModule.test_dataloader: using val_dataloader "
            "(test split disabled by default).[/yellow]"
        )
        return self.val_dataloader()
