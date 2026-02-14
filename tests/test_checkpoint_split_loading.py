from __future__ import annotations

from pathlib import Path

import pytest
import torch

from retracker.utils.checkpoint import infer_dinov3_only_checkpoint_path, load_retracker_state_dict


def test_infer_dinov3_only_checkpoint_path_for_wo_dinov3() -> None:
    path = Path("weights/retracker_b1.7_wo_dinov3.ckpt")
    out = infer_dinov3_only_checkpoint_path(path)
    assert out == Path("weights/retracker_b1.7_dinov3_only.ckpt")


def test_infer_dinov3_only_checkpoint_path_for_no_dinov3() -> None:
    path = Path("weights/retracker_light_b1.7_no_dinov3.ckpt")
    out = infer_dinov3_only_checkpoint_path(path)
    assert out == Path("weights/retracker_light_b1.7_dinov3_only.ckpt")


def test_load_retracker_state_dict_merges_split_checkpoints(tmp_path: Path) -> None:
    main_ckpt = tmp_path / "retracker_b1.7_wo_dinov3.ckpt"
    dinov3_ckpt = tmp_path / "retracker_b1.7_dinov3_only.ckpt"

    torch.save({"state_dict": {"matcher.head.weight": torch.tensor([1.0])}}, main_ckpt)
    torch.save({"state_dict": {"matcher.backbone.model.cls_token": torch.tensor([2.0])}}, dinov3_ckpt)

    merged, meta = load_retracker_state_dict(main_ckpt)

    assert "matcher.head.weight" in merged
    assert "matcher.backbone.model.cls_token" in merged
    assert meta["main_checkpoint"] == str(main_ckpt)
    assert meta["dinov3_checkpoint"] == str(dinov3_ckpt)
    assert meta["main_num_keys"] == 1
    assert meta["dinov3_num_keys"] == 1
    assert meta["merged_num_keys"] == 2


def test_load_retracker_state_dict_raises_when_split_companion_missing(tmp_path: Path) -> None:
    main_ckpt = tmp_path / "retracker_light_b1.7_wo_dinov3.ckpt"
    torch.save({"state_dict": {"matcher.head.weight": torch.tensor([1.0])}}, main_ckpt)

    with pytest.raises(FileNotFoundError):
        _ = load_retracker_state_dict(main_ckpt)

