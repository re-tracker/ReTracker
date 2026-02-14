from __future__ import annotations

from types import SimpleNamespace

import torch


def _make_loss():  # noqa: ANN001
    from retracker.training.losses.retracker_loss import ReTrackerLoss

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(()))

    cfg = {
        "sparse_spvs": True,
        "task_type": "tracking",
        "sliding_wz": 1,
        "corr_num_levels": 1,
        "corr_radius": 1,
        "flow_loss_weights": 0.0,
        "wo_safe_mask": False,
        "multi_focal_loss": SimpleNamespace(
            alpha_class=1.0,
            num_classes=1,
            alpha_bin=1.0,
            gamma=2.0,
        ),
        "pos_weight": 1.0,
        "neg_weight": 1.0,
        "fine_type": "debug",
        "video_loss_thresh": 0.0,
    }

    return ReTrackerLoss(cfg, model=_DummyModel())


def test_occlusion_loss_uses_occs_when_available() -> None:
    """Regression: occlusion GT must use `occs`/`valids`, not raw `visibles`.

    Some datasets (e.g. PointOdyssey / Kubric-derived) expose:
    - visibles: "not-occluded" (can still be out-of-frame)
    - valids: "visible & in-frame"
    - occs: ~valids
    """
    loss_fn = _make_loss()

    data = {
        "images": torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        # Visible (not occluded) in both frames, but becomes invalid/out-of-frame at frame 1.
        "visibles": torch.tensor([[[True], [True]]], dtype=torch.bool),
        "valids": torch.tensor([[[True], [False]]], dtype=torch.bool),
        "occs": torch.tensor([[[False], [True]]], dtype=torch.bool),
    }

    # Predict "occluded" for the predicted frame (frame 1).
    preds = {
        "updated_pos_nlvl": torch.zeros((1, 1, 1, 2), dtype=torch.float32),
        "updated_occ_nlvl": torch.full((1, 1, 1, 1), 10.0, dtype=torch.float32),
    }

    loss = loss_fn._compute_video_loss_occ(data, preds)
    assert float(loss) < 0.1


def test_occlusion_loss_treats_invalid_as_occluded_even_if_occs_false() -> None:
    """Out-of-frame / invalid points must be supervised as occluded.

    Some datasets expose `occs` as "object-occlusion only" and `valids` as an
    in-frame indicator. For TAP-Vid-style evaluation, both should count as
    occlusion (occluded OR out-of-frame).
    """
    loss_fn = _make_loss()

    data = {
        "images": torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        "visibles": torch.tensor([[[True], [True]]], dtype=torch.bool),
        # Frame 1 is invalid/out-of-frame.
        "valids": torch.tensor([[[True], [False]]], dtype=torch.bool),
        # `occs` does NOT mark out-of-frame as occluded.
        "occs": torch.tensor([[[False], [False]]], dtype=torch.bool),
    }

    preds = {
        "updated_pos_nlvl": torch.zeros((1, 1, 1, 2), dtype=torch.float32),
        "updated_occ_nlvl": torch.full((1, 1, 1, 1), 10.0, dtype=torch.float32),
    }

    loss = loss_fn._compute_video_loss_occ(data, preds)
    assert float(loss) < 0.1
