from pathlib import Path


def test_eval_default_checkpoint_alias_is_latest():
    text = Path("configs/eval/default_config_eval.yaml").read_text(encoding="utf-8")
    assert "checkpoint: latest" in text
