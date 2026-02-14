import copy

import torch
import torch.nn as nn

from retracker.models.modules.roma_decoder import ROMATransformerDecoder3


class _Identity(nn.Module):
    def forward(self, x):
        return x


class _TemporalAggregatorStub(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return tokens.mean(dim=1)


class _PatchHeadStub(nn.Module):
    def forward(
        self,
        final_tokens: torch.Tensor,
        prev_state: torch.Tensor | None = None,
        spatial_bias: torch.Tensor | None = None,
    ):
        pred = final_tokens[..., :4]
        state = final_tokens.mean(dim=1)
        return pred, (state,)


def _build_decoder(mode: str | None = None, fusion_weight: float = 1.0):
    config = {
        "d_model": 8,
        "nhead": 2,
        "layer_num": 2,
        "patch_size": 49,
        "block_type": "base",
        "shared_kv": True,
        "multi_frame_decoder": True,
        "hybrid_temporal_fusion_weight": fusion_weight,
    }
    if mode is not None:
        config["multi_frame_decoder_mode"] = mode

    decoder = ROMATransformerDecoder3(config)
    decoder.blocks = nn.ModuleList([_Identity(), _Identity()])
    decoder.blocks2 = nn.ModuleList([_Identity()])
    decoder.gated = _Identity()
    decoder.patch_head = _PatchHeadStub()
    decoder.temporal_aggregator = _TemporalAggregatorStub()
    return decoder


def test_decode_all_frames_hybrid_injects_temporal_fusion():
    torch.manual_seed(0)
    base = _build_decoder(mode="per_frame")
    hybrid = copy.deepcopy(base)
    hybrid.multi_frame_decoder_mode = "hybrid"
    hybrid.hybrid_temporal_fusion_weight = 1.0

    tokens = torch.randn(2, 3, 49, 8)

    out_base, _, _ = base(tokens, decode_all_frames=True)
    out_hybrid, _, _ = hybrid(tokens, decode_all_frames=True)

    assert base.temporal_aggregator.calls == 0
    assert hybrid.temporal_aggregator.calls == 1
    assert out_base.shape == out_hybrid.shape == (2, 3, 49, 4)
    assert not torch.allclose(out_base, out_hybrid)


def test_decode_all_frames_default_mode_keeps_independent_path():
    decoder = _build_decoder(mode=None)
    tokens = torch.randn(1, 2, 49, 8)

    out, _, _ = decoder(tokens, decode_all_frames=True)

    assert decoder.multi_frame_decoder_mode == "per_frame"
    assert decoder.temporal_aggregator.calls == 0
    assert out.shape == (1, 2, 49, 4)


def test_decode_all_frames_target_frames_only_decodes_tail_frames():
    decoder = _build_decoder(mode="hybrid")
    tokens = torch.randn(1, 5, 49, 8)

    out, _, _ = decoder(tokens, decode_all_frames=True, decode_all_frames_target_frames=2)

    assert out.shape == (1, 2, 49, 4)
