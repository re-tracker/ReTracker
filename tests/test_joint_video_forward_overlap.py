import torch

from retracker.models.retracker import ReTracker


def _build_video_forward_stub(total_frames: int):
    matcher = ReTracker.__new__(ReTracker)
    matcher.mem_manager = type("Mem", (), {"reset_all_memory": lambda self: None})()
    matcher.use_joint_video_forward = True
    matcher.joint_video_forward_frames = 4
    matcher.joint_video_forward_sliding = True
    matcher.joint_video_forward_overlap = 0.5
    matcher.corr_num_levels = 3
    matcher.tracking_visibility_threshold = 0.1
    matcher.matching_visibility_threshold = 0.5
    matcher.task_mode = "tracking"

    calls = []

    def _get_visibility_threshold():
        return matcher.tracking_visibility_threshold

    def _joint_forward_with_first_frame(chunk_data, mode, return_dense_flow):
        chunk_t = int(chunk_data["images"].shape[1])
        calls.append(chunk_t)

        b = int(chunk_data["images"].shape[0])
        n = int(chunk_data["queries"].shape[1])
        bn = b * n

        # Output is constant per chunk so overlap averaging should keep same values.
        mkpts = torch.ones((bn, chunk_t, 2), dtype=torch.float32)
        vis_scores = torch.full((bn, chunk_t, 1), 0.9, dtype=torch.float32)
        pred_vis = vis_scores > 0.1

        return {
            "mkpts1_f": mkpts,
            "pred_visibles": pred_vis,
            "visibility_scores": vis_scores,
        }

    matcher._get_visibility_threshold = _get_visibility_threshold
    matcher._joint_forward_with_first_frame = _joint_forward_with_first_frame
    matcher._joint_video_forward_sliding = ReTracker._joint_video_forward_sliding.__get__(
        matcher, ReTracker
    )
    matcher.video_forward = ReTracker.video_forward.__get__(matcher, ReTracker)

    data = {
        "images": torch.zeros((1, total_frames, 3, 8, 8), dtype=torch.float32),
        "queries": torch.tensor([[[2.0, 2.0], [4.0, 4.0]]], dtype=torch.float32),
    }
    return matcher, data, calls


def test_joint_video_forward_sliding_overlap_covers_full_timeline():
    matcher, data, calls = _build_video_forward_stub(total_frames=10)

    out = matcher.video_forward(data, mode="eval", return_dense_flow=False)

    # With window=4, overlap=2 => stride=2 over T=10 gives chunk sizes [4,4,4,4].
    assert calls == [4, 4, 4, 4]
    assert out["mkpts1_f"].shape == (2, 10, 2)
    assert out["pred_visibles"].shape == (2, 10, 1)
    assert out["visibility_scores"].shape == (2, 10, 1)


def test_joint_video_forward_sliding_accepts_overlap_ratio():
    matcher, data, calls = _build_video_forward_stub(total_frames=10)
    matcher.joint_video_forward_overlap = 0.5

    _ = matcher.video_forward(data, mode="eval", return_dense_flow=False)

    # Ratio 0.5 on window 4 resolves to 2 overlap frames.
    assert calls == [4, 4, 4, 4]


def test_joint_video_forward_sliding_handles_tail_chunk_when_needed():
    matcher, data, calls = _build_video_forward_stub(total_frames=9)

    out = matcher.video_forward(data, mode="eval", return_dense_flow=False)

    # For T=9 with stride=2, windows start at 0/2/4/6 -> chunk sizes [4,4,4,3].
    assert calls == [4, 4, 4, 3]
    assert out["mkpts1_f"].shape == (2, 9, 2)
