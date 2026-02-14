from __future__ import annotations

from pathlib import Path


def test_lightning_module_does_not_log_scalars_with_epoch_step():
    """Avoid TensorBoard out-of-order steps (causes broken/empty scalar panels)."""
    src = Path("retracker/training/lightning_module.py").read_text(encoding="utf-8")
    assert "global_step=self.current_epoch" not in src


def test_tensorboard_tag_normalization():
    from retracker.training.utils.tb_tags import normalize_tb_tag

    assert normalize_tb_tag("loss", namespace="train") == "train/loss/total"
    assert normalize_tb_tag("loss_c", namespace="train") == "train/loss/coarse"
    assert normalize_tb_tag("Fine/epe", namespace="train") == "train/metrics/fine/epe"
    assert normalize_tb_tag("Fine/epe@iter_2", namespace="train") == "train/metrics/fine/epe/iter_2"
    assert normalize_tb_tag("Fine/pck@8", namespace="train") == "train/metrics/fine/pck/8px"
    assert normalize_tb_tag("some/custom", namespace="train") == "train/some/custom"
