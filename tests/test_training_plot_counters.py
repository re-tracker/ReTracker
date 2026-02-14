from __future__ import annotations

from types import SimpleNamespace


def _minimal_pl_config() -> dict:
    return {
        "retracker_config": {"debug_mode": False, "debug_batches": 0},
        "loss_config": {},
        "viz_config": {"enable_plotting": True, "matches_plot_interval": 50, "plot_mode": "evaluation"},
    }


def test_plot_counters_initialized(monkeypatch):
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

    assert module._train_task_plot_counts == {"matching": 0, "tracking": 0}
    assert module._val_task_plot_counts == {"matching": 0, "tracking": 0}

