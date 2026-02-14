from __future__ import annotations

import torch
from omegaconf import OmegaConf


def _make_loss_module() -> object:
    from retracker.training.losses.retracker_loss import ReTrackerLoss

    cfg = OmegaConf.create(
        {
            "task_type": "causal_video_matching",
            "sparse_spvs": True,
            "sliding_wz": 8,
            "corr_num_levels": 3,
            "corr_radius": 3,
            "flow_loss_weights": 0.05,
            "wo_safe_mask": False,
            "multi_focal_loss": {
                "alpha_class": 1.0,
                "alpha_bin": 0.01,
                "num_classes": 4096,
                "gamma": 2.0,
            },
            "pos_weight": 1.0,
            "neg_weight": 1.0,
            "fine_type": "l2_with_std",
            "video_loss_thresh": 256,
            "fine_weight": 1.0,
            "coarse_weight": 1.0,
            "train_fine": True,
            "compute_flow_loss": False,
            "kl_weight": 0.1,
        }
    )

    model = torch.nn.Linear(1, 1)
    return ReTrackerLoss(cfg, model=model)


def test_occ_loss_ignores_pixel_level_occs_shape_mismatch() -> None:
    loss_mod = _make_loss_module()

    B, T, N = 1, 3, 4
    data = {
        "images": torch.zeros((B, T, 3, 8, 8), dtype=torch.float32),
        "visibles": torch.ones((B, T, N), dtype=torch.bool),
        "valids": torch.ones((B, T, N), dtype=torch.bool),
        "occs": torch.zeros((B, T, 1, 8, 8), dtype=torch.bool),
    }
    preds = {
        "updated_pos_nlvl": torch.zeros((B * N, T, 2, 2), dtype=torch.float32),
        "updated_occ_nlvl": torch.zeros((B * N, T, 2, 1), dtype=torch.float32),
    }

    loss = loss_mod._compute_video_loss_occ(data, preds)
    assert torch.isfinite(loss)

