import torch
import torch.nn as nn

from retracker.training.misc import apply_activation_checkpointing


def test_apply_activation_checkpointing_wraps_each_module_independently() -> None:
    model = nn.Sequential(
        nn.Linear(2, 2, bias=False),
        nn.Linear(2, 2, bias=False),
    )

    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
        model[1].weight.copy_(2.0 * torch.eye(2))

    x = torch.tensor([[1.0, 3.0]], requires_grad=True)
    baseline0 = model[0](x).detach().clone()
    baseline1 = model[1](x).detach().clone()

    apply_activation_checkpointing(model, [nn.Linear])

    wrapped0 = model[0](x)
    wrapped1 = model[1](x)

    assert torch.allclose(wrapped0, baseline0)
    assert torch.allclose(wrapped1, baseline1)

