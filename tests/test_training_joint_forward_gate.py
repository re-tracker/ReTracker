from __future__ import annotations

from types import SimpleNamespace

import torch


def _minimal_pl_config() -> dict:
    return {
        "retracker_config": {"debug_mode": False, "debug_batches": 0},
        "loss_config": {"compute_flow_loss": False},
        "viz_config": {"enable_plotting": False, "matches_plot_interval": 10**9},
    }


def test_causal_video_forward_uses_joint_path_when_sliding_enabled(monkeypatch):
    from retracker.training.lightning_module import PL_ReTracker

    def fake_init_matcher_and_loss(self):
        self.matcher = SimpleNamespace(
            use_joint_video_forward=True,
            joint_video_forward_frames=24,
            joint_video_forward_sliding=True,
            joint_forward_sequence=lambda *_args, **_kwargs: {
                "mkpts1_f": torch.zeros((2, 23, 2), dtype=torch.float32),
                "fine_certainty_logits": torch.zeros((2, 23, 1), dtype=torch.float32),
                "fine_occlusion_logits": torch.zeros((2, 23, 1), dtype=torch.float32),
                "pred_visibles": torch.ones((2, 23, 1), dtype=torch.bool),
                "updated_pos_nlvl_flow": None,
                "pred_cls_queries": torch.zeros((1, 23, 2, 8), dtype=torch.float32),
                "b_ids": torch.tensor([0, 0], dtype=torch.long),
            },
        )
        self.loss = SimpleNamespace(
            loss_config={"compute_flow_loss": False},
            causal_video_forward=lambda *_args, **_kwargs: {"loss": torch.tensor(0.0)},
        )

    monkeypatch.setattr(PL_ReTracker, "_initialize_matcher_and_loss", fake_init_matcher_and_loss)

    module = PL_ReTracker(config=_minimal_pl_config(), profiler=None)

    def _fail_construct_pairs(_data):
        raise AssertionError("legacy pairwise path should not run when sliding joint path is enabled")

    monkeypatch.setattr("retracker.training.lightning_module.construct_pairs", _fail_construct_pairs)

    data = {
        "images": torch.zeros((1, 48, 3, 8, 8), dtype=torch.float32),
        "queries": torch.zeros((1, 2, 2), dtype=torch.float32),
        "gt_cls_ids_S": torch.zeros((1, 24, 2), dtype=torch.long),
        "gt_cls_ids_vis_S": torch.ones((1, 24, 2), dtype=torch.long),
        "loss_scalars": {"loss": torch.tensor(0.0)},
    }
    video_logs = {}

    _video_res, loss_dict = module._causal_video_forward_and_compute_loss(data, video_logs)

    assert "loss" in loss_dict

