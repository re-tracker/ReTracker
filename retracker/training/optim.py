"""Optimizer and LR scheduler builders used by the training stack."""

from __future__ import annotations

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR, MultiStepLR


def build_optimizer(model: torch.nn.Module, config):
    """Build an optimizer from a config object.

    The config is expected to have fields:
      - name: "adam" | "adamw"
      - lr, eps, betas, fused
      - optional: weight_decay, amsgrad
    """
    name = config.name
    lr = config.lr
    eps = config.eps
    betas = config.betas
    fused = config.fused
    weight_decay = float(getattr(config, "weight_decay", 0.0) or 0.0)
    amsgrad = bool(getattr(config, "amsgrad", False) or False)

    def is_backbone_param(param_name: str) -> bool:
        return "backbone" in param_name or "loftr_coarse" in param_name

    backbone_params = []
    other_params = []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_backbone_param(param_name):
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": lr, "retracker_group": "main"})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr, "retracker_group": "backbone"})

    if not param_groups:
        raise ValueError("No trainable parameters found for optimizer construction")

    if name == "adam":
        return torch.optim.Adam(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            fused=fused,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            fused=fused,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )

    raise ValueError(f"TRAINER.OPTIMIZER = {name} is not a valid optimizer!")


def build_scheduler(config, optimizer):
    """Build a Lightning-compatible LR scheduler dict from config.

    Returns:
        dict with keys:
          - scheduler: torch lr_scheduler
          - interval: 'step' or 'epoch'
          - monitor: (optional)
          - frequency: (optional)
    """
    scheduler = {"interval": config.scheduler_interval}
    name = config.scheduler

    if name == "MultiStepLR":
        scheduler["scheduler"] = MultiStepLR(optimizer, config.mslr_milestones, gamma=config.mslr_gamma)
        return scheduler
    if name == "CosineAnnealing":
        scheduler["scheduler"] = CosineAnnealingLR(optimizer, config.cosa_tmax)
        return scheduler
    if name == "ExponentialLR":
        scheduler["scheduler"] = ExponentialLR(optimizer, config.elr_gamma)
        return scheduler

    raise NotImplementedError(f"Unknown scheduler: {name}")
