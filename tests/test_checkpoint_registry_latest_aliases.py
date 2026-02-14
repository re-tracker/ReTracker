from __future__ import annotations

from pathlib import Path

from retracker.utils.ckpt_registry import CheckpointRegistry, resolve_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_registry_contains_latest_aliases() -> None:
    registry = CheckpointRegistry.load(project_root=REPO_ROOT)
    assert registry.has_alias("latest")
    assert registry.has_alias("latest-standard")
    assert registry.has_alias("latest-light")


def test_resolve_latest_alias_points_to_standard_checkpoint() -> None:
    resolved = resolve_checkpoint("latest", project_root=REPO_ROOT)
    assert resolved.resolved_from_alias == "latest"
    assert resolved.main.name == "retracker_b1.7_wo_dinov3.ckpt"


def test_resolve_latest_light_alias_points_to_light_checkpoint() -> None:
    resolved = resolve_checkpoint("latest-light", project_root=REPO_ROOT)
    assert resolved.resolved_from_alias == "latest-light"
    assert resolved.main.name == "retracker_light_b1.7_wo_dinov3.ckpt"
