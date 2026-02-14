from __future__ import annotations

from pathlib import Path


def test_debug_profile_uses_pointodyssey_and_megadepth_subset() -> None:
    text = Path("configs/train/debug/stage4_debug.yaml").read_text(encoding="utf-8")

    assert "- pointodyssey" in text
    assert "train_debug_list_real.txt" in text


def test_standard_profile_uses_panning_movie_megadepth_scannet_mix() -> None:
    cfg = Path("configs/train/stage4_standard.yaml")
    assert cfg.exists(), "Missing standard stage4 profile config"

    text = cfg.read_text(encoding="utf-8")
    assert "- panning_movie" in text
    assert "- MegaDepth" in text
    assert "- ScanNet" in text
    assert "- 0.5" in text


def test_train_script_references_standard_profile() -> None:
    script = Path("scripts/train/train.sh").read_text(encoding="utf-8")
    assert "configs/train/stage4_unified.yaml" in script
    assert "configs/train/stage4_standard.yaml" in script


def test_train_script_supports_env_default_overrides() -> None:
    script = Path("scripts/train/train.sh").read_text(encoding="utf-8")

    assert "RETRACKER_TRAINER_NUM_NODES" in script
    assert "RETRACKER_TRAINER_DEVICES" in script
    assert "RETRACKER_TRAINER_STRATEGY" in script
    assert "RETRACKER_BATCH_SIZE" in script
    assert "RETRACKER_TRACKING_DATASET_NAMES_JSON" in script
    assert "RETRACKER_TRACKING_SEQUENCE_LENGTH" in script
    assert "RETRACKER_SEQUENCE_MODE" in script
    assert "RETRACKER_JOINT_VIDEO_FRAMES" in script
    assert "RETRACKER_JOINT_VIDEO_SLIDING" in script
    assert "RETRACKER_JOINT_VIDEO_OVERLAP" in script
    assert "RETRACKER_PRETRAINED_CKPT" in script


def test_panning_debug_ddp_wrapper_exists() -> None:
    wrapper = Path("scripts/train/train_stage4_panning_debug_ddp.sh")
    assert wrapper.exists(), "Missing panning debug wrapper"

    text = wrapper.read_text(encoding="utf-8")
    assert "train.sh stage4" in text
    assert "RETRACKER_TRAINER_NUM_NODES" in text
    assert "RETRACKER_TRACKING_DATASET_NAMES_JSON" in text


def test_remote_offline24_wrapper_exists() -> None:
    wrapper = Path("scripts/train/train_stage4_remote_offline24.sh")
    assert wrapper.exists(), "Missing remote offline24 wrapper"

    text = wrapper.read_text(encoding="utf-8")
    assert "train.sh stage4" in text
    assert "RETRACKER_TRACKING_SEQUENCE_LENGTH" in text
    assert "RETRACKER_SEQUENCE_MODE" in text
    assert "RETRACKER_JOINT_VIDEO_FRAMES" in text
    assert "RETRACKER_JOINT_VIDEO_SLIDING" in text
    assert "RETRACKER_JOINT_VIDEO_OVERLAP" in text
    assert "RETRACKER_PRETRAINED_CKPT" in text


def test_standard_profile_is_overlay_style() -> None:
    text = Path("configs/train/stage4_standard.yaml").read_text(encoding="utf-8")
    assert "class_path" not in text
