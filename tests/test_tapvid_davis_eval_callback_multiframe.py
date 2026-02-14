from __future__ import annotations

from dataclasses import dataclass

from retracker.training.callbacks import TapVidDavisEvalCallback


@dataclass
class _DummyRefinement:
    multi_frame_decoder: bool = False


@dataclass
class _DummyModel:
    use_joint_video_forward: bool = False
    joint_video_forward_frames: int = 4
    joint_video_forward_sliding: bool = False
    joint_video_forward_overlap: float = 0.0
    multi_frame_decoder: bool = False
    matches_refinement: _DummyRefinement = _DummyRefinement()


def test_eval_sequence_mode_sliding_window_enables_multiframe_runtime() -> None:
    callback = TapVidDavisEvalCallback(
        every_n_epochs=1,
        eval_sequence_mode="sliding_window",
        eval_joint_video_forward_frames=12,
        eval_joint_video_forward_overlap=0.5,
        eval_multi_frame_decoder=True,
    )
    model = _DummyModel()

    snapshot = callback._capture_eval_runtime(model)
    callback._apply_eval_runtime(model)

    assert model.use_joint_video_forward is True
    assert model.joint_video_forward_sliding is True
    assert model.joint_video_forward_frames == 12
    assert model.joint_video_forward_overlap == 0.5
    assert model.multi_frame_decoder is True
    assert model.matches_refinement.multi_frame_decoder is True

    callback._restore_eval_runtime(model, snapshot)
    assert model.use_joint_video_forward is False
    assert model.joint_video_forward_sliding is False
    assert model.joint_video_forward_frames == 4
    assert model.joint_video_forward_overlap == 0.0
    assert model.multi_frame_decoder is False
    assert model.matches_refinement.multi_frame_decoder is False


def test_eval_sequence_mode_offline_alias_maps_to_sliding_window() -> None:
    callback = TapVidDavisEvalCallback(
        every_n_epochs=1,
        eval_sequence_mode="offline",
    )
    model = _DummyModel()

    callback._apply_eval_runtime(model)

    assert model.use_joint_video_forward is True
    assert model.joint_video_forward_sliding is True
    assert model.multi_frame_decoder is True


def test_eval_sequence_mode_inherit_keeps_runtime_settings() -> None:
    callback = TapVidDavisEvalCallback(
        every_n_epochs=1,
        eval_sequence_mode="inherit",
    )
    model = _DummyModel(
        use_joint_video_forward=True,
        joint_video_forward_frames=8,
        joint_video_forward_sliding=True,
        joint_video_forward_overlap=0.25,
        multi_frame_decoder=True,
        matches_refinement=_DummyRefinement(multi_frame_decoder=True),
    )

    callback._apply_eval_runtime(model)

    assert model.use_joint_video_forward is True
    assert model.joint_video_forward_frames == 8
    assert model.joint_video_forward_sliding is True
    assert model.joint_video_forward_overlap == 0.25
    assert model.multi_frame_decoder is True
    assert model.matches_refinement.multi_frame_decoder is True

