from __future__ import annotations

from collections import Counter

import torch
from torch.utils.data import ConcatDataset, Dataset

from retracker.data.datasets.sampler import TaskSynchronizedBatchSampler


class _DummyDataset(Dataset[int]):
    def __init__(self, length: int, sample_ratio: float = 1.0) -> None:
        self._length = int(length)
        self.sample_ratio = float(sample_ratio)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> int:
        return int(index)


def test_task_synchronized_batch_sampler_bucketize_off_by_one() -> None:
    # Regression test: when shuffling batches across subsets, the sampler maps a global batch index
    # to (subset_id, local_batch_id) using `torch.bucketize`. The bucket boundary values (e.g. 25)
    # must map to the *next* subset, otherwise local_batch_id becomes out-of-range.
    ds0 = _DummyDataset(length=100, sample_ratio=1.0)
    ds1 = _DummyDataset(length=100, sample_ratio=1.0)
    concat = ConcatDataset([ds0, ds1])

    sampler = TaskSynchronizedBatchSampler(
        data_source=concat,
        batch_size=1,
        n_samples_per_subset=25,
        subset_replacement=True,
        shuffle=True,
        repeat=1,
        seed=0,
        rank=0,
        world_size=1,
    )

    batches = list(iter(sampler))
    assert len(batches) == 50
    assert all(len(batch) == 1 for batch in batches)

    flat = torch.tensor([idx for batch in batches for idx in batch], dtype=torch.int64)
    assert int(flat.min()) >= 0
    assert int(flat.max()) < len(concat)

    counts = Counter(int(x >= len(ds0)) for x in flat.tolist())
    assert counts[0] == 25
    assert counts[1] == 25


def test_task_synchronized_batch_sampler_syncs_batch_order_across_ranks() -> None:
    ds0 = _DummyDataset(length=100, sample_ratio=1.0)
    ds1 = _DummyDataset(length=100, sample_ratio=1.0)
    concat = ConcatDataset([ds0, ds1])

    sampler_rank0 = TaskSynchronizedBatchSampler(
        data_source=concat,
        batch_size=5,
        n_samples_per_subset=25,
        subset_replacement=True,
        shuffle=True,
        repeat=1,
        seed=123,
        rank=0,
        world_size=2,
    )
    sampler_rank1 = TaskSynchronizedBatchSampler(
        data_source=concat,
        batch_size=5,
        n_samples_per_subset=25,
        subset_replacement=True,
        shuffle=True,
        repeat=1,
        seed=123,
        rank=1,
        world_size=2,
    )

    batches0 = list(iter(sampler_rank0))
    batches1 = list(iter(sampler_rank1))
    assert len(batches0) == len(batches1)

    # Each batch is homogeneous by construction; use the first idx to infer subset.
    subset_ids0 = [int(batch[0] >= len(ds0)) for batch in batches0]
    subset_ids1 = [int(batch[0] >= len(ds0)) for batch in batches1]
    assert subset_ids0 == subset_ids1
