from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import torch

from retracker.training.callbacks import SaveSharedCheckpointCallback


def test_save_shared_checkpoint_writes_wo_and_dinov3_companion(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "checkpoints"
    dump_dir = run_dir / "version_shared_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)

    source_last = ckpt_dir / "last.ckpt"
    torch.save(
        {
            "state_dict": {
                "matcher.head.weight": torch.tensor([1.0]),
                "matcher.backbone.model.cls_token": torch.tensor([2.0]),
            }
        },
        source_last,
    )

    monkeypatch.setenv("RETRACKER_SAVE_WO_DINOV3", "1")
    monkeypatch.setenv("RETRACKER_EXPORT_DINOV3_ONLY", "1")

    callback = SaveSharedCheckpointCallback()
    trainer = SimpleNamespace(
        sanity_checking=False,
        global_rank=0,
        current_epoch=3,
        checkpoint_callback=SimpleNamespace(dirpath=str(ckpt_dir)),
    )
    pl_module = SimpleNamespace(dump_dir=str(dump_dir))

    callback.on_validation_epoch_end(trainer, pl_module)

    shared_last = dump_dir / "last.ckpt"
    wo_ckpt = dump_dir / "last_wo_dinov3.ckpt"
    dinov3_only = dump_dir / "dinov3_only.ckpt"

    assert shared_last.exists()
    assert shared_last.is_symlink() or os.path.samefile(shared_last, source_last)
    assert wo_ckpt.exists()
    assert dinov3_only.exists()

    wo_obj = torch.load(wo_ckpt, map_location="cpu", weights_only=True)
    wo_sd = wo_obj["state_dict"]
    assert "matcher.head.weight" in wo_sd
    assert "matcher.backbone.model.cls_token" not in wo_sd
    assert wo_obj["retracker_ckpt_meta"]["dinov3_stripped"] is True
    assert wo_obj["retracker_ckpt_meta"]["dinov3_companion_name"] == "dinov3_only.ckpt"

    dino_obj = torch.load(dinov3_only, map_location="cpu", weights_only=True)
    dino_sd = dino_obj["state_dict"]
    assert "matcher.backbone.model.cls_token" in dino_sd
    assert "matcher.head.weight" not in dino_sd
