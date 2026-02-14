from __future__ import annotations

import torch


def test_joint_dino_global_attention_is_identity_with_gate_zero() -> None:
    from retracker.models.modules.joint_dino_global_attention import JointDinoGlobalAttention

    mod = JointDinoGlobalAttention(
        d_model=32, config={"enabled": True, "layer_num": 1, "nhead": 4, "max_frames": 8}
    )
    mod.eval()

    x = torch.randn(2, 3, 4, 32)
    y = mod(x)

    # gate is initialized to 0.0 -> exact identity.
    assert torch.equal(y, x)


def test_joint_dino_global_attention_skips_compute_when_disabled() -> None:
    from retracker.models.modules.joint_dino_global_attention import JointDinoGlobalAttention

    mod = JointDinoGlobalAttention(d_model=16, config={"enabled": False, "layer_num": 2, "nhead": 4})
    mod.eval()

    x = torch.randn(1, 2, 3, 16)
    y = mod(x)
    assert torch.equal(y, x)

