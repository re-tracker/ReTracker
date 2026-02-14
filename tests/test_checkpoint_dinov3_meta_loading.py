from __future__ import annotations

from pathlib import Path

import pytest
import torch

from retracker.utils.checkpoint import load_retracker_state_dict


def test_load_retracker_state_dict_uses_meta_companion_name(tmp_path: Path) -> None:
    main_ckpt = tmp_path / "last_wo_dinov3.ckpt"
    companion_ckpt = tmp_path / "dinov3_only.ckpt"

    torch.save(
        {
            "state_dict": {"matcher.head.weight": torch.tensor([1.0])},
            "retracker_ckpt_meta": {
                "dinov3_stripped": True,
                "dinov3_companion_name": "dinov3_only.ckpt",
            },
        },
        main_ckpt,
    )
    torch.save(
        {
            "state_dict": {"matcher.backbone.model.cls_token": torch.tensor([2.0])},
            "retracker_ckpt_meta": {"dinov3_only": True},
        },
        companion_ckpt,
    )

    merged, meta = load_retracker_state_dict(main_ckpt)
    assert "matcher.head.weight" in merged
    assert "matcher.backbone.model.cls_token" in merged
    assert meta["main_dinov3_stripped"] is True
    assert meta["dinov3_checkpoint"] == str(companion_ckpt)


def test_load_retracker_state_dict_raises_when_meta_companion_missing(tmp_path: Path) -> None:
    main_ckpt = tmp_path / "last_wo_dinov3.ckpt"
    torch.save(
        {
            "state_dict": {"matcher.head.weight": torch.tensor([1.0])},
            "retracker_ckpt_meta": {
                "dinov3_stripped": True,
                "dinov3_companion_name": "dinov3_only.ckpt",
            },
        },
        main_ckpt,
    )

    with pytest.raises(FileNotFoundError):
        _ = load_retracker_state_dict(main_ckpt)

