from __future__ import annotations

from omegaconf import OmegaConf


class _NoLenWithDatasetLength:
    def __init__(self, length: int = 10) -> None:
        self.dataset_length = int(length)

    def __getitem__(self, index: int):
        return {
            "images": 0,
            "trajs": 0,
            "occs": 0,
            "valids": 0,
            "dataset_name": "movi-e",
            "scene_name": "scene",
        }


def test_unified_dataset_wrapper_len_uses_dataset_length_fallback() -> None:
    from retracker.training.unified_data_module import UnifiedDatasetWrapper

    ds = _NoLenWithDatasetLength(length=37)
    wrapper = UnifiedDatasetWrapper(
        original_dataset=ds,
        config=OmegaConf.create({}),
        sample_ratio=1.0,
        task_type="tracking",
        dataset_name="panning_movie",
    )

    assert len(wrapper) == 37

