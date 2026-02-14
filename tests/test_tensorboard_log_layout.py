from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf


def test_trainer_default_sets_stable_tensorboard_version():
    cfg = OmegaConf.load("configs/train/trainer_default.yaml")
    assert cfg.logger.init_args.version == "tb"


def test_train_sh_overrides_tensorboard_version():
    script = Path("scripts/train/train.sh").read_text(encoding="utf-8")
    assert "--trainer.logger.init_args.version=" in script
