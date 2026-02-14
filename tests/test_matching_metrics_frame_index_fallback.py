from __future__ import annotations

import torch


def test_matching_metrics_handles_single_frame_predictions_without_index_error():
    """Regression test for matching metrics when temporal dim is 1.

    Some matching batches provide `pred_trajs/trajs/valids` with shape [B, 1, ...].
    The metric path must not assume frame index 1 exists.
    """
    from retracker.training.lightning_module import PL_ReTracker

    module = PL_ReTracker.__new__(PL_ReTracker)
    module.config = {}

    called = {"ok": False}

    def fake_compute_matching_metrics(batch):
        called["ok"] = True
        assert "mkpts0_f" in batch
        assert "mkpts1_f" in batch
        assert "b_ids" in batch
        return {}, None

    module._compute_matching_metrics = fake_compute_matching_metrics

    batch = {
        "queries": torch.zeros((1, 4, 2), dtype=torch.float32),
        "pred_trajs": torch.zeros((1, 1, 4, 2), dtype=torch.float32),
        "trajs": torch.zeros((1, 1, 4, 2), dtype=torch.float32),
        "valids": torch.ones((1, 1, 4), dtype=torch.bool),
        "mconf": torch.ones((1, 4, 1), dtype=torch.float32),
    }

    module.compute_metrics_for_matching_task(
        batch,
        batch_idx=0,
        config=module.config,
        mode="Train",
        has_gt_pos=True,
    )

    assert called["ok"] is True


def test_matching_metrics_detaches_tensors_for_numpy_metrics():
    from retracker.training.lightning_module import PL_ReTracker

    module = PL_ReTracker.__new__(PL_ReTracker)
    module.config = {}

    captured = {}

    def fake_compute_matching_metrics(batch):
        captured["mkpts0_f_requires_grad"] = batch["mkpts0_f"].requires_grad
        captured["mkpts1_f_requires_grad"] = batch["mkpts1_f"].requires_grad
        captured["mconf_requires_grad"] = batch["mconf"].requires_grad
        return {}, None

    module._compute_matching_metrics = fake_compute_matching_metrics

    batch = {
        "queries": torch.zeros((1, 4, 2), dtype=torch.float32),
        "pred_trajs": torch.zeros((1, 1, 4, 2), dtype=torch.float32, requires_grad=True),
        "trajs": torch.zeros((1, 1, 4, 2), dtype=torch.float32),
        "valids": torch.ones((1, 1, 4), dtype=torch.bool),
        "mconf": torch.ones((1, 4, 1), dtype=torch.float32, requires_grad=True),
    }

    module.compute_metrics_for_matching_task(
        batch,
        batch_idx=0,
        config=module.config,
        mode="Train",
        has_gt_pos=True,
    )

    assert captured["mkpts0_f_requires_grad"] is False
    assert captured["mkpts1_f_requires_grad"] is False
    assert captured["mconf_requires_grad"] is False
