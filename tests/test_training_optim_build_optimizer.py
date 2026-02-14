from __future__ import annotations

from types import SimpleNamespace

import torch


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.loftr_coarse = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 2)


def test_build_optimizer_respects_weight_decay_and_splits_backbone_group() -> None:
    from retracker.training.optim import build_optimizer

    model = _DummyModel()
    cfg = SimpleNamespace(
        name="adamw",
        lr=1e-3,
        eps=1e-8,
        betas=(0.9, 0.999),
        fused=False,
        weight_decay=0.01,
        amsgrad=True,
    )

    optim = build_optimizer(model, cfg)
    groups = {g.get("retracker_group"): g for g in optim.param_groups}

    assert set(groups) == {"main", "backbone"}
    assert groups["main"]["lr"] == cfg.lr
    assert groups["backbone"]["lr"] == cfg.lr
    assert groups["main"]["weight_decay"] == cfg.weight_decay
    assert groups["backbone"]["weight_decay"] == cfg.weight_decay

