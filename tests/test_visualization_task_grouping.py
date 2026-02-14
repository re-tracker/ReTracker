from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def _minimal_pl_config() -> dict:
    return {
        "retracker_config": {"debug_mode": False, "debug_batches": 0},
        "loss_config": {},
        "viz_config": {
            "enable_plotting": True,
            "matches_plot_interval": 1,
            "plot_mode": "evaluation",
        },
    }


def _make_module(monkeypatch):
    from retracker.training.lightning_module import PL_ReTracker

    def fake_init_matcher_and_loss(self):
        self.matcher = SimpleNamespace(
            model_task_type="causal_video_matching",
            set_task_mode=lambda mode: None,
            mem_manager=SimpleNamespace(reset_all_memory=lambda: None),
        )
        self.loss = SimpleNamespace()

    monkeypatch.setattr(PL_ReTracker, "_initialize_matcher_and_loss", fake_init_matcher_and_loss)

    module = PL_ReTracker(config=_minimal_pl_config(), profiler=None)
    module.trainer = SimpleNamespace(global_rank=0, world_size=1)
    return module


def test_infer_task_group_keeps_matching_group_for_multiframe_matching():
    from retracker.training.lightning_module import PL_ReTracker

    batch = {
        "task_type": ["matching"],
        "images": torch.zeros((1, 12, 3, 8, 8), dtype=torch.float32),
    }

    assert PL_ReTracker._infer_task_mode_from_batch(batch) == "tracking"
    assert PL_ReTracker._infer_task_group_from_batch(batch) == "matching"


def test_log_visualization_uses_task_group_namespace_for_video(monkeypatch):
    module = _make_module(monkeypatch)

    captured_tags: list[str] = []

    class _Experiment:
        def add_video(self, tag, *_args, **_kwargs):
            captured_tags.append(str(tag))

    class _Logger:
        experiment = _Experiment()
    module.trainer = SimpleNamespace(
        global_rank=0,
        world_size=1,
        global_step=0,
        loggers=[_Logger()],
    )

    def fake_make_tracking_videos(_prepared_data, _config, mode="evaluation"):
        vid = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        return {mode: np.stack([vid], axis=0)}

    monkeypatch.setattr(
        "retracker.training.utils.plotting.make_tracking_videos",
        fake_make_tracking_videos,
    )

    prepared_data = {
        "is_matching_plotting": False,
    }

    module._log_visualization(prepared_data, mode="Train", task_group="matching")
    module._log_visualization(prepared_data, mode="Train", task_group="tracking")

    assert "vis/train/matching/evaluation/pair-0" in captured_tags
    assert "vis/train/tracking/evaluation/pair-0" in captured_tags
