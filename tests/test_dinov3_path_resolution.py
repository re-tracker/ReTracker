from __future__ import annotations

import os
import uuid


def test_normalize_repo_dir_prefers_env_for_auto(monkeypatch) -> None:
    from retracker.models.backbone.dino_backbone_v3 import _normalize_repo_dir

    monkeypatch.setenv("DINOV3_LOCATION", "/tmp/dinov3_repo")
    assert _normalize_repo_dir("auto") == "/tmp/dinov3_repo"
    assert _normalize_repo_dir(None) == "/tmp/dinov3_repo"
    assert _normalize_repo_dir("/explicit/repo") == "/explicit/repo"


def test_resolve_dinov3_local_path_finds_repo_weights_dir(tmp_path) -> None:
    from retracker.models.backbone.dino_backbone_v3 import _resolve_dinov3_local_path

    repo_dir = tmp_path / "dinov3"
    weights_dir = repo_dir / "weights"
    weights_dir.mkdir(parents=True)

    filename = f"dinov3_test_{uuid.uuid4().hex}.pth"
    target = weights_dir / filename
    target.write_bytes(b"x")

    resolved = _resolve_dinov3_local_path(f"weights/{filename}", repo_dir=str(repo_dir))
    assert resolved == str(target.resolve())


def test_resolve_dinov3_local_path_returns_absolute_fallback() -> None:
    from retracker.models.backbone.dino_backbone_v3 import _resolve_dinov3_local_path

    rel = f"weights/nonexistent_{uuid.uuid4().hex}.pth"
    resolved = _resolve_dinov3_local_path(rel, repo_dir=None)

    assert os.path.isabs(resolved)
    assert resolved.endswith(rel)

