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

    module = PL_ReTracker(config=_minimal_pl_config(), profiler=None)
    module.trainer = SimpleNamespace(global_rank=0, callbacks=[], logger=None)
    return module


def test_on_fit_start_registers_tapvid_eval_callback_with_multiframe_overrides(monkeypatch):
    from retracker.training.callbacks import TapVidDavisEvalCallback

    module = _make_module(monkeypatch)

    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", "2")
    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_SEQUENCE_MODE", "sliding_window")
    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_FRAMES", "24")
    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_OVERLAP", "0.5")
    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_MULTI_FRAME_DECODER", "1")

    module.on_fit_start()

    assert len(module.trainer.callbacks) == 1
    callback = module.trainer.callbacks[0]
    assert isinstance(callback, TapVidDavisEvalCallback)
    assert callback.every_n_epochs == 2
    assert callback.eval_sequence_mode == "sliding_window"
    assert callback.eval_joint_video_forward_frames == 24
    assert callback.eval_joint_video_forward_overlap == 0.5
    assert callback.eval_multi_frame_decoder is True


def test_on_fit_start_skips_when_disabled(monkeypatch):
    module = _make_module(monkeypatch)
    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", "0")

    module.on_fit_start()

    assert len(module.trainer.callbacks) == 0


def test_on_fit_start_auto_uses_sliding_eval_only_for_multiframe_training(monkeypatch):
    from retracker.training.callbacks import TapVidDavisEvalCallback

    module = _make_module(monkeypatch)
    module.matcher.use_joint_video_forward = True
    module.matcher.joint_video_forward_sliding = True
    module.matcher.joint_video_forward_frames = 18
    module.matcher.joint_video_forward_overlap = 0.5

    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", "1")
    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_SEQUENCE_MODE", raising=False)
    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_FRAMES", raising=False)
    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_OVERLAP", raising=False)
    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_MULTI_FRAME_DECODER", raising=False)

    module.on_fit_start()

    assert len(module.trainer.callbacks) == 1
    callback = module.trainer.callbacks[0]
    assert isinstance(callback, TapVidDavisEvalCallback)
    assert callback.eval_sequence_mode == "sliding_window"
    assert callback.eval_joint_video_forward_frames == 18
    assert callback.eval_joint_video_forward_overlap == 0.5
    assert callback.eval_multi_frame_decoder is True


def test_on_fit_start_auto_uses_online_eval_for_non_multiframe_training(monkeypatch):
    from retracker.training.callbacks import TapVidDavisEvalCallback

    module = _make_module(monkeypatch)
    module.matcher.use_joint_video_forward = False
    module.matcher.joint_video_forward_sliding = False

    monkeypatch.setenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", "1")
    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_SEQUENCE_MODE", raising=False)
    monkeypatch.delenv("RETRACKER_TAPVID_DAVIS_EVAL_MULTI_FRAME_DECODER", raising=False)

    module.on_fit_start()

    assert len(module.trainer.callbacks) == 1
    callback = module.trainer.callbacks[0]
    assert isinstance(callback, TapVidDavisEvalCallback)
    assert callback.eval_sequence_mode == "online"
    assert callback.eval_multi_frame_decoder is False
