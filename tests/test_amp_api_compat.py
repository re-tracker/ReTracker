from __future__ import annotations

from pathlib import Path

import torch

from retracker.models.modules.torch_compat import custom_fwd_compatible


def test_supervision_does_not_use_deprecated_torch_cuda_amp_autocast() -> None:
    source = Path("retracker/training/supervision.py").read_text(encoding="utf-8")

    assert "from torch.cuda.amp import autocast" not in source
    assert "torch.cuda.amp.autocast" not in source


def test_custom_fwd_compatible_decorator_executes_function() -> None:
    @custom_fwd_compatible
    def add_one(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    result = add_one(torch.tensor(2.0))
    assert torch.equal(result, torch.tensor(3.0))

