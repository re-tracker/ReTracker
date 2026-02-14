from __future__ import annotations

from types import SimpleNamespace


def _minimal_pl_config() -> dict:
    return {
        "retracker_config": {"debug_mode": False, "debug_batches": 0},
        "loss_config": {},
        "viz_config": {"enable_plotting": False, "matches_plot_interval": 10**9},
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
    return PL_ReTracker(config=_minimal_pl_config(), profiler=None)


class _FakeTapVidDavisEvalCallback:
    def __init__(self, every_n_epochs: int = 2, **kwargs):
        self.every_n_epochs = int(every_n_epochs)
        self.kwargs = kwargs


def test_on_fit_start_enables_tapvid_davis_eval_every_2_epochs_by_default(monkeypatch):
    import retracker.training.callbacks as callbacks

    module = _make_module(monkeypatch)
    trainer = SimpleNamespace(callbacks=[], global_rank=0)
    module.trainer = trainer

    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", raising=False)
    monkeypatch.setattr(callbacks, "TapVidDavisEvalCallback", _FakeTapVidDavisEvalCallback)

    module.on_fit_start()

    assert len(trainer.callbacks) == 1
    callback = trainer.callbacks[0]
    assert isinstance(callback, _FakeTapVidDavisEvalCallback)
    assert callback.every_n_epochs == 2


def test_on_fit_start_disables_tapvid_davis_eval_when_env_is_zero(monkeypatch):
    import retracker.training.callbacks as callbacks

    module = _make_module(monkeypatch)
    trainer = SimpleNamespace(callbacks=[], global_rank=0)
    module.trainer = trainer

    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", "0")
    monkeypatch.setattr(callbacks, "TapVidDavisEvalCallback", _FakeTapVidDavisEvalCallback)

    module.on_fit_start()

    assert trainer.callbacks == []

