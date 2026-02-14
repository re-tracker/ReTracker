from retracker.models.retrackerbase import apply_sequence_mode_defaults


def _base_cfg():
    return {
        "sequence_mode": "online",
        "use_joint_video_forward": False,
        "joint_video_forward_frames": 12,
        "joint_video_forward_sliding": False,
        "joint_video_forward_overlap": 0.5,
        "multi_frame_decoder": False,
        "pips_refinement": {
            "multi_frame_decoder": False,
            "multi_frame_decoder_mode": "hybrid",
            "hybrid_temporal_fusion_weight": 1.0,
        },
    }


def test_sequence_mode_sliding_window_enables_multiframe_defaults():
    cfg = _base_cfg()
    cfg["sequence_mode"] = "sliding_window"

    out = apply_sequence_mode_defaults(cfg)

    assert out["use_joint_video_forward"] is True
    assert out["joint_video_forward_sliding"] is True
    assert out["joint_video_forward_frames"] == 12
    assert out["joint_video_forward_overlap"] == 0.5
    assert out["multi_frame_decoder"] is True
    assert out["pips_refinement"]["multi_frame_decoder"] is True
    assert out["pips_refinement"]["multi_frame_decoder_mode"] == "hybrid"


def test_sequence_mode_offline_legacy_alias_maps_to_sliding_window():
    cfg = _base_cfg()
    cfg["sequence_mode"] = "offline"

    out = apply_sequence_mode_defaults(cfg)

    assert out["use_joint_video_forward"] is True
    assert out["joint_video_forward_sliding"] is True
    assert out["multi_frame_decoder"] is True
    assert out["pips_refinement"]["multi_frame_decoder"] is True


def test_sequence_mode_online_keeps_user_settings():
    cfg = _base_cfg()
    cfg["sequence_mode"] = "online"
    cfg["joint_video_forward_frames"] = 6
    cfg["joint_video_forward_overlap"] = 0.25
    cfg["pips_refinement"]["multi_frame_decoder_mode"] = "per_frame"

    out = apply_sequence_mode_defaults(cfg)

    assert out["use_joint_video_forward"] is False
    assert out["joint_video_forward_sliding"] is False
    assert out["multi_frame_decoder"] is False
    assert out["joint_video_forward_frames"] == 6
    assert out["joint_video_forward_overlap"] == 0.25
    assert out["pips_refinement"]["multi_frame_decoder_mode"] == "per_frame"
