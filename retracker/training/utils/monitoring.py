from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any

import torch


def compute_global_grad_norm(
    parameters: Iterable[torch.nn.Parameter], norm_type: float = 2.0
) -> float:
    """Compute global gradient norm (best-effort, no side effects)."""

    grads: list[torch.Tensor] = []
    for p in parameters:
        grad = getattr(p, "grad", None)
        if grad is None:
            continue
        if not isinstance(grad, torch.Tensor):
            continue
        grads.append(grad.detach())

    if not grads:
        return 0.0

    if norm_type == float("inf"):
        return float(max(g.abs().max().item() for g in grads))

    total = 0.0
    for g in grads:
        param_norm = float(g.norm(norm_type).item())
        total += param_norm**norm_type
    return float(total ** (1.0 / norm_type))


def infer_batch_size(batch: Any) -> int | None:
    """Best-effort batch size inference for logging/perf metrics."""

    if isinstance(batch, torch.Tensor) and batch.ndim >= 1:
        return int(batch.shape[0])

    if isinstance(batch, dict):
        images = batch.get("images")
        if isinstance(images, torch.Tensor) and images.ndim >= 1:
            return int(images.shape[0])

        # Fallback: first tensor-like value.
        for v in batch.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                return int(v.shape[0])

    return None

