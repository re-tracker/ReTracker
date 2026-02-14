from __future__ import annotations

from types import SimpleNamespace

import torch


def _minimal_pl_config() -> dict:
    return {
        "retracker_config": {"debug_mode": False, "debug_batches": 0},
        "loss_config": {},
        "viz_config": {"enable_plotting": False, "matches_plot_interval": 10**9},
    }


def _make_module(monkeypatch):
    from retracker.training.lightning_module import PL_ReTracker

    def fake_init_matcher_and_loss(self):
        self.matcher = SimpleNamespace(
            model_task_type="causal_video_matching",
            set_task_mode=lambda mode: None,
            mem_manager=SimpleNamespace(reset_all_memory=lambda: None),
        )
        self.loss = SimpleNamespace()

    monkeypatch.setattr(PL_ReTracker, "_initialize_matcher_and_loss", fake_init_matcher_and_loss)

    module = PL_ReTracker(config=_minimal_pl_config(), profiler=None)
    module.trainer = SimpleNamespace(global_rank=0, world_size=1)
    return module


def test_unified_training_logs_dataset_split_tags_for_matching(monkeypatch):
    module = _make_module(monkeypatch)

    def fake_matching(batch, type):
        batch["loss_scalars"] = {
            "loss": torch.tensor(1.0),
            "loss_f": torch.tensor(0.5),
        }
        batch["metrics"] = {
            "Fine/pck@8": torch.tensor(0.7),
        }
        return {"loss": torch.tensor(1.0)}

    monkeypatch.setattr(module, "_trainval_image_matching", fake_matching, raising=False)

    calls: list[str] = []

    def fake_log(name, *args, **kwargs):
        calls.append(str(name))

    monkeypatch.setattr(module, "log", fake_log)

    batch = {
        "images": torch.zeros((1, 2, 1, 8, 8), dtype=torch.float32),
        "task_type": ["matching"],
        "scene_name": ["dummy_scene"],
        "dataset_name": ["dummy_dataset"],
    }

    module._unified_training_step(batch, batch_idx=0)

    assert "train/loss/total" in calls
    assert "train/matching/loss/total" in calls
    assert "train/loss/fine" in calls
    assert "train/matching/loss/fine" in calls
    assert "train/metrics/fine/pck/8px" in calls
    assert "train/matching/metrics/fine/pck/8px" in calls
    assert "train/compare/loss/total/matching" in calls
    assert "train/compare/loss/fine/matching" in calls
    assert "train/compare/metrics/fine/pck/8px/matching" in calls


def test_validation_logs_dataset_split_tags_for_tracking(monkeypatch):
    module = _make_module(monkeypatch)

    def fake_val_step(batch, batch_idx):
        # Simulate tracking path outputs
        batch["loss_scalars"] = {
            "loss": torch.tensor(2.0),
            "loss_f": torch.tensor(1.0),
        }
        batch["metrics"] = {
            "Fine/pck@8": torch.tensor(0.8),
        }
        return {"loss": torch.tensor(2.0)}

    monkeypatch.setattr(module, "_unified_validation_step", fake_val_step)

    calls: list[str] = []

    def fake_log(name, *args, **kwargs):
        calls.append(str(name))

    monkeypatch.setattr(module, "log", fake_log)

    batch = {
        "images": torch.zeros((1, 4, 1, 8, 8), dtype=torch.float32),
        "task_type": ["tracking"],
        "scene_name": ["dummy_scene"],
        "dataset_name": ["dummy_dataset"],
    }

    module.validation_step(batch, batch_idx=0)

    assert "val/loss/total" in calls
    assert "val/tracking/loss/total" in calls
    assert "val/loss/fine" in calls
    assert "val/tracking/loss/fine" in calls
    assert "val/metrics/fine/pck/8px" in calls
    assert "val/tracking/metrics/fine/pck/8px" in calls
    assert "val/compare/loss/total/tracking" in calls
    assert "val/compare/loss/fine/tracking" in calls
    assert "val/compare/metrics/fine/pck/8px/tracking" in calls


def test_validation_skips_non_scalar_metrics(monkeypatch):
    module = _make_module(monkeypatch)

    def fake_val_step(batch, batch_idx):
        batch["loss_scalars"] = {
            "loss": torch.tensor(2.0),
        }
        batch["metrics"] = {
            "Fine/pck@8": torch.tensor(0.8),
            "identifiers": ["a#b"],
        }
        return {"loss": torch.tensor(2.0)}

    monkeypatch.setattr(module, "_unified_validation_step", fake_val_step)

    calls: list[str] = []

    def fake_log(name, *args, **kwargs):
        calls.append(str(name))

    monkeypatch.setattr(module, "log", fake_log)

    batch = {
        "images": torch.zeros((1, 4, 1, 8, 8), dtype=torch.float32),
        "task_type": ["tracking"],
    }

    module.validation_step(batch, batch_idx=0)

    assert "val/metrics/fine/pck/8px" in calls
    assert all("identifiers" not in name for name in calls)


def test_compare_tag_builder_uses_normalized_core_path(monkeypatch):
    module = _make_module(monkeypatch)
    tag = module._build_task_compare_tag(
        "Fine/pck@8",
        mode_namespace="train",
        task_mode="matching",
    )
    assert tag == "train/compare/metrics/fine/pck/8px/matching"
