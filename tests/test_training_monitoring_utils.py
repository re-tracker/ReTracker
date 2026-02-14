from __future__ import annotations

import torch


def test_compute_global_grad_norm_returns_zero_when_no_grads():
    from retracker.training.utils.monitoring import compute_global_grad_norm

    m = torch.nn.Linear(4, 3)
    for p in m.parameters():
        p.grad = None
    assert compute_global_grad_norm(m.parameters()) == 0.0


def test_compute_global_grad_norm_matches_l2_norm():
    from retracker.training.utils.monitoring import compute_global_grad_norm

    p1 = torch.nn.Parameter(torch.zeros(2, 2))
    p2 = torch.nn.Parameter(torch.zeros(3))
    p1.grad = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    p2.grad = torch.tensor([0.0, 0.0, 12.0])
    # sqrt(3^2 + 4^2 + 12^2) = 13
    assert compute_global_grad_norm([p1, p2]) == 13.0


def test_infer_batch_size_prefers_images_tensor():
    from retracker.training.utils.monitoring import infer_batch_size

    batch = {"images": torch.zeros(5, 2, 3, 8, 8)}
    assert infer_batch_size(batch) == 5
