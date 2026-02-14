from __future__ import annotations

from types import SimpleNamespace

import retracker.utils.checkpoint as ckpt_utils


class _DummyModel:
    def __init__(self) -> None:
        self.loaded_state_dict = None
        self.loaded_strict = None

    def load_state_dict(self, state_dict, strict: bool = True):  # noqa: ANN001
        self.loaded_state_dict = state_dict
        self.loaded_strict = strict
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])


def test_load_state_dict_from_pl_checkpoint_uses_cpu_map_location(monkeypatch, tmp_path):
    called = {}

    def _fake_torch_load(path, *args, **kwargs):  # noqa: ANN001
        called["path"] = path
        called["args"] = args
        called["kwargs"] = kwargs
        # Minimal Lightning checkpoint shape.
        return {"state_dict": {"matcher.foo": 1, "loss.bar": 2}}

    # Patch torch.load where it's actually used (safe_torch_load helper).
    monkeypatch.setattr(ckpt_utils.torch, "load", _fake_torch_load)

    ckpt = tmp_path / "ckpt.ckpt"
    ckpt.write_bytes(b"dummy")

    model = _DummyModel()
    from retracker.inference.engine import ReTrackerEngine

    ReTrackerEngine.load_state_dict_from_pl_checkpoint(object(), model, str(ckpt))

    # On CPU-only machines, loading GPU-trained checkpoints must use map_location="cpu".
    assert called["kwargs"].get("map_location") == "cpu"
    assert called["kwargs"].get("weights_only") is True

    # Keys are filtered/normalized before loading.
    assert model.loaded_state_dict == {"foo": 1}
    assert model.loaded_strict is True


def test_load_state_dict_from_pl_checkpoint_falls_back_to_non_strict(monkeypatch, tmp_path):
    """Newer models may add parameters; older checkpoints must still load."""

    called = {"load_calls": 0}

    def _fake_torch_load(path, *args, **kwargs):  # noqa: ANN001
        _ = path, args
        called["kwargs"] = kwargs
        return {"state_dict": {"matcher.foo": 1}}

    monkeypatch.setattr(ckpt_utils.torch, "load", _fake_torch_load)

    ckpt = tmp_path / "ckpt.ckpt"
    ckpt.write_bytes(b"dummy")

    class _StrictFailModel(_DummyModel):
        def load_state_dict(self, state_dict, strict: bool = True):  # noqa: ANN001
            called["load_calls"] += 1
            self.loaded_state_dict = state_dict
            self.loaded_strict = strict
            if strict:
                raise RuntimeError("strict load failed")
            return SimpleNamespace(missing_keys=["new_param"], unexpected_keys=[])

    model = _StrictFailModel()
    from retracker.inference.engine import ReTrackerEngine

    ReTrackerEngine.load_state_dict_from_pl_checkpoint(object(), model, str(ckpt))

    assert called["kwargs"].get("map_location") == "cpu"
    assert called["kwargs"].get("weights_only") is True
    assert called["load_calls"] == 2
    assert model.loaded_state_dict == {"foo": 1}
    assert model.loaded_strict is False


def test_load_state_dict_from_split_checkpoint_merges_companion(monkeypatch, tmp_path):
    called_paths = []

    def _fake_torch_load(path, *args, **kwargs):  # noqa: ANN001
        _ = args, kwargs
        called_paths.append(str(path))
        if str(path).endswith("_wo_dinov3.ckpt"):
            return {"state_dict": {"matcher.foo": 1}}
        if str(path).endswith("_dinov3_only.ckpt"):
            return {"state_dict": {"matcher.backbone.model.cls_token": 2}}
        raise AssertionError(f"Unexpected path: {path}")

    monkeypatch.setattr(ckpt_utils.torch, "load", _fake_torch_load)

    main_ckpt = tmp_path / "retracker_b1.7_wo_dinov3.ckpt"
    dinov3_ckpt = tmp_path / "retracker_b1.7_dinov3_only.ckpt"
    main_ckpt.write_bytes(b"dummy")
    dinov3_ckpt.write_bytes(b"dummy")

    model = _DummyModel()
    from retracker.inference.engine import ReTrackerEngine

    ReTrackerEngine.load_state_dict_from_pl_checkpoint(object(), model, str(main_ckpt))

    assert str(main_ckpt) in called_paths
    assert str(dinov3_ckpt) in called_paths
    assert model.loaded_state_dict == {"foo": 1, "backbone.model.cls_token": 2}

