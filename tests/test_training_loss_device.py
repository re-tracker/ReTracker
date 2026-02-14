from __future__ import annotations

import torch
from omegaconf import OmegaConf


def _minimal_loss_config():
    return OmegaConf.create(
        {
            "sparse_spvs": True,
            "task_type": "tracking",
            "sliding_wz": 8,
            "corr_num_levels": 1,
            "corr_radius": 1,
            "flow_loss_weights": 0.0,
            "wo_safe_mask": False,
            "multi_focal_loss": {
                "alpha_class": 1.0,
                "alpha_bin": 0.01,
                "num_classes": 8,
                "gamma": 2.0,
            },
            "pos_weight": 1.0,
            "neg_weight": 1.0,
            "fine_type": "l2_with_std",
            "video_loss_thresh": 256,
            "coarse_weight": 1.0,
            "fine_weight": 1.0,
            "matching_fine_weight": 1.0,
            "compute_flow_loss": False,
        }
    )


def test_consistency_loss_uses_predictions_device() -> None:
    """Regression test: avoid device mismatch when modules move devices.

    Historically ReTrackerLoss cached a `self.device` at init time (CPU) and
    used it for zero tensors even after the module was moved to another device.
    This caused runtime errors when adding the consistency loss to CUDA tensors.
    """

    from retracker.training.losses.retracker_loss import ReTrackerLoss

    dummy_model = torch.nn.Linear(1, 1)
    loss = ReTrackerLoss(config=_minimal_loss_config(), model=dummy_model)

    # Simulate Lightning moving the module to another device after init.
    loss = loss.to(device="meta")

    preds = {"updated_pos_nlvl": torch.zeros((2, 1, 3, 2), device="meta")}
    out = loss._compute_consistency_loss(preds)

    assert isinstance(out, torch.Tensor)
    assert out.device.type == "meta"

