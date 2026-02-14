from __future__ import annotations

from collections import Counter

from torch.utils.data import ConcatDataset, Dataset

from retracker.data.datasets.sampler import TaskSynchronizedBatchSampler


class _DummyDataset(Dataset[int]):
    def __init__(self, length: int, sample_ratio: float = 1.0, override: int | None = None) -> None:
        self._length = int(length)
        self.sample_ratio = float(sample_ratio)
        if override is not None:
            self.n_samples_per_subset_override = int(override)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> int:
        return int(index)


def test_task_sampler_respects_per_dataset_n_samples_override() -> None:
    # ds0 default 25, ds1 override 50 => 25 + 50 batches when batch_size=1.
    ds0 = _DummyDataset(length=100, sample_ratio=1.0)
    ds1 = _DummyDataset(length=100, sample_ratio=1.0, override=50)
    concat = ConcatDataset([ds0, ds1])

    sampler = TaskSynchronizedBatchSampler(
        data_source=concat,
        batch_size=1,
        n_samples_per_subset=25,
        subset_replacement=True,
        shuffle=False,
        repeat=1,
        seed=0,
        rank=0,
        world_size=1,
    )

    batches = list(iter(sampler))
    assert len(batches) == 75

    flat = [idx for batch in batches for idx in batch]
    counts = Counter(int(x >= len(ds0)) for x in flat)
    assert counts[0] == 25
    assert counts[1] == 50

