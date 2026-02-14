from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from retracker.models.backbone.layers.attention import MemEffAttention
from retracker.models.backbone.layers.block import Block


@dataclass(frozen=True)
class JointDinoGlobalAttentionConfig:
    enabled: bool = False
    layer_num: int = 2
    nhead: int = 8
    max_frames: int = 32


class JointDinoGlobalAttention(nn.Module):
    """Global attention over DINO tokens across frames.

    Input/Output tensor format:
      x: [B, T, HW, C]

    Notes:
    - When disabled, this module is a pure identity and does not allocate any
      extra parameters/blocks (important for DDP: avoids unused parameters).
    - When enabled, `gate` is initialized to 0.0 so the module starts as an
      exact identity mapping: out = x.
    """

    def __init__(self, d_model: int, config: dict | JointDinoGlobalAttentionConfig | None = None):
        super().__init__()
        if config is None:
            cfg = JointDinoGlobalAttentionConfig()
        elif isinstance(config, JointDinoGlobalAttentionConfig):
            cfg = config
        else:
            cfg = JointDinoGlobalAttentionConfig(
                enabled=bool(config.get("enabled", False)),
                layer_num=int(config.get("layer_num", 2)),
                nhead=int(config.get("nhead", 8)),
                max_frames=int(config.get("max_frames", 32)),
            )

        self.enabled = bool(cfg.enabled)
        self.max_frames = int(cfg.max_frames)

        if not self.enabled:
            self.blocks = nn.Identity()
            self.frame_embed = None
            self.gate = None
            return

        self.frame_embed = nn.Parameter(torch.zeros(self.max_frames, d_model))
        self.gate = nn.Parameter(torch.zeros(()))  # 0 -> identity, 1 -> full module

        if int(cfg.layer_num) <= 0:
            self.blocks = nn.Identity()
        else:
            self.blocks = nn.Sequential(
                *[
                    Block(d_model, int(cfg.nhead), attn_class=MemEffAttention)
                    for _ in range(int(cfg.layer_num))
                ]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if x.dim() != 4:
            raise ValueError(f"Expected x to be 4D [B, T, HW, C], got shape {tuple(x.shape)}")

        frame_embed = self.frame_embed
        gate = self.gate
        if frame_embed is None or gate is None:
            return x

        b, t, hw, c = x.shape
        if t > frame_embed.shape[0]:
            raise ValueError(
                f"Input has T={t} frames, but frame_embed only supports up to "
                f"{frame_embed.shape[0]} (max_frames)."
            )

        x = x + frame_embed[:t].view(1, t, 1, c)
        x_flat = x.reshape(b, t * hw, c)
        y = self.blocks(x_flat)
        out = x_flat + gate * (y - x_flat)
        return out.reshape(b, t, hw, c)


__all__ = ["JointDinoGlobalAttention", "JointDinoGlobalAttentionConfig"]

