from __future__ import annotations


def test_attention_unbind_fallback_available_without_xformers() -> None:
    from retracker.models.backbone.layers import attention as attn

    assert callable(attn.unbind)

