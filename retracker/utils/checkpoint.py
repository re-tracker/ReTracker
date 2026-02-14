"""Checkpoint loading helpers.

We prefer `torch.load(..., weights_only=True)` where possible:
- safer (avoids unpickling arbitrary objects),
- often faster for Lightning checkpoints when we only need tensors.

We keep a small compatibility fallback for older Torch versions or checkpoints
that require a full load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from retracker.utils.rich_utils import CONSOLE
from retracker.utils.ckpt_registry import resolve_checkpoint


def safe_torch_load(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    weights_only: bool = True,
) -> Any:
    """Load a torch checkpoint with a safe default.

    Args:
        path: Checkpoint path.
        map_location: Where to load tensors (default: CPU).
        weights_only: Prefer weights-only loading when supported.

    Returns:
        The deserialized checkpoint object (usually a dict).
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        # Older torch versions: no `weights_only` kwarg.
        return torch.load(path, map_location=map_location)
    except Exception as exc:
        if not weights_only:
            raise

        # Some checkpoints may require a full load (e.g. legacy pickled objects).
        CONSOLE.print(
            f"[yellow]safe_torch_load: weights_only load failed for {path!s} "
            f"({type(exc).__name__}: {exc}); retrying full load[/yellow]"
        )
        return torch.load(path, map_location=map_location, weights_only=False)  # Contains non-tensor data


STATE_DICT_KEYS: tuple[str, ...] = ("state_dict", "model_state_dict", "model", "net")

DINOV3_SPLIT_TOKENS: tuple[str, ...] = ("_wo_dinov3", "_no_dinov3")
DINOV3_ONLY_TOKEN: str = "_dinov3_only"
DINOV3_DEFAULT_COMPANION_NAME: str = "dinov3_only.ckpt"

DINOV3_STATE_PREFIXES: tuple[str, ...] = (
    "matcher.backbone.model.",
    "matcher.backbone.cnn_stage1.",
    "matcher.backbone.cnn_stage2.",
    "backbone.model.",
    "backbone.cnn_stage1.",
    "backbone.cnn_stage2.",
)


def is_dinov3_state_key(key: str) -> bool:
    """Whether a state_dict key belongs to the DINOv3+ConvNeXt frozen backbone."""
    key_s = str(key)
    return any(key_s.startswith(prefix) for prefix in DINOV3_STATE_PREFIXES)


def split_dinov3_state_dict(state_dict: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split state_dict into (non_dinov3, dinov3_only)."""
    non_dinov3: dict[str, Any] = {}
    dinov3_only: dict[str, Any] = {}
    for key, value in state_dict.items():
        if is_dinov3_state_key(str(key)):
            dinov3_only[str(key)] = value
        else:
            non_dinov3[str(key)] = value
    return non_dinov3, dinov3_only


def extract_state_dict(ckpt_obj: Any, *, checkpoint_path: str | Path | None = None) -> dict[str, Any]:
    """Extract a state_dict-like mapping from common checkpoint formats."""
    state_dict = None
    if isinstance(ckpt_obj, dict):
        for key in STATE_DICT_KEYS:
            candidate = ckpt_obj.get(key)
            if isinstance(candidate, dict):
                state_dict = candidate
                break
        if state_dict is None:
            state_dict = ckpt_obj

    if not isinstance(state_dict, dict):
        path_repr = f" for checkpoint={checkpoint_path!s}" if checkpoint_path is not None else ""
        raise TypeError(
            f"Unsupported checkpoint format{path_repr}: "
            f"{type(ckpt_obj)!r}"
        )
    return state_dict


def infer_dinov3_only_checkpoint_path(checkpoint_path: str | Path) -> Path | None:
    """Infer `*_dinov3_only.ckpt` companion path from split checkpoint naming."""
    ckpt_path = Path(checkpoint_path)
    name = ckpt_path.name
    for token in DINOV3_SPLIT_TOKENS:
        if token in name:
            return ckpt_path.with_name(name.replace(token, DINOV3_ONLY_TOKEN, 1))
    return None


def load_retracker_state_dict(
    checkpoint_path: str | Path,
    *,
    dinov3_checkpoint_path: str | Path | None = None,
    map_location: str | torch.device = "cpu",
    weights_only: bool = True,
    require_companion_for_split: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ReTracker checkpoint(s), auto-merging split DINOv3 weights.

    Args:
        checkpoint_path: Main checkpoint path. Can be a full ckpt or a
            split `*_wo_dinov3.ckpt` / `*_no_dinov3.ckpt` checkpoint.
        dinov3_checkpoint_path: Optional explicit DINOv3-only checkpoint path.
            When omitted and `checkpoint_path` matches split naming, the helper
            auto-infers `*_dinov3_only.ckpt` in the same directory.
        map_location: `torch.load` map location.
        weights_only: Prefer tensors-only load when possible.
        require_companion_for_split: If `True`, missing inferred companion
            checkpoint raises FileNotFoundError.

    Returns:
        (merged_state_dict, meta)
    """
    resolved = resolve_checkpoint(checkpoint_path)
    main_path = Path(resolved.main)
    if not main_path.is_file():
        alias_tip = ""
        if resolved.resolved_from_alias:
            alias_tip = f" (alias={resolved.resolved_from_alias})"
        raise FileNotFoundError(f"Checkpoint not found: {main_path}{alias_tip}")

    resolved_dinov3: Path | None = None
    inferred_from_name: Path | None = None
    if dinov3_checkpoint_path is not None:
        explicit = resolve_checkpoint(dinov3_checkpoint_path)
        resolved_dinov3 = Path(explicit.main)
        if not resolved_dinov3.is_file():
            raise FileNotFoundError(f"DINOv3 checkpoint not found: {resolved_dinov3}")
    elif resolved.companion is not None and Path(resolved.companion).is_file():
        resolved_dinov3 = Path(resolved.companion)
    else:
        inferred_from_name = infer_dinov3_only_checkpoint_path(main_path)
        if inferred_from_name is not None and inferred_from_name.is_file():
            resolved_dinov3 = inferred_from_name

    main_obj = safe_torch_load(main_path, map_location=map_location, weights_only=weights_only)
    main_state = extract_state_dict(main_obj, checkpoint_path=main_path)

    main_meta = main_obj.get("retracker_ckpt_meta") if isinstance(main_obj, dict) else None
    main_dinov3_stripped = bool(main_meta.get("dinov3_stripped")) if isinstance(main_meta, dict) else False

    missing_candidates: list[Path] = []
    if resolved_dinov3 is None and inferred_from_name is not None:
        missing_candidates.append(inferred_from_name)

    if resolved_dinov3 is None and main_dinov3_stripped:
        companion_name = (
            str(main_meta.get("dinov3_companion_name"))
            if isinstance(main_meta, dict) and main_meta.get("dinov3_companion_name")
            else DINOV3_DEFAULT_COMPANION_NAME
        )
        companion_path = main_path.with_name(companion_name)
        if companion_path.is_file():
            resolved_dinov3 = companion_path
        else:
            missing_candidates.append(companion_path)

    if resolved_dinov3 is None and require_companion_for_split and missing_candidates:
        deduped: list[str] = []
        for candidate in missing_candidates:
            candidate_str = str(candidate)
            if candidate_str not in deduped:
                deduped.append(candidate_str)
        raise FileNotFoundError(
            "Split checkpoint detected but DINOv3 companion is missing: "
            f"main={main_path}, expected one of {deduped}"
        )

    if resolved_dinov3 is None:
        return dict(main_state), {
            "main_checkpoint": str(main_path),
            "dinov3_checkpoint": None,
            "resolved_alias": resolved.resolved_from_alias,
            "registry_meta": resolved.metadata,
            "main_dinov3_stripped": main_dinov3_stripped,
            "main_num_keys": len(main_state),
            "dinov3_num_keys": 0,
            "merged_num_keys": len(main_state),
        }

    dinov3_obj = safe_torch_load(
        resolved_dinov3,
        map_location=map_location,
        weights_only=weights_only,
    )
    dinov3_state = extract_state_dict(dinov3_obj, checkpoint_path=resolved_dinov3)

    merged_state = dict(main_state)
    merged_state.update(dinov3_state)

    return merged_state, {
        "main_checkpoint": str(main_path),
        "dinov3_checkpoint": str(resolved_dinov3),
        "resolved_alias": resolved.resolved_from_alias,
        "registry_meta": resolved.metadata,
        "main_dinov3_stripped": main_dinov3_stripped,
        "main_num_keys": len(main_state),
        "dinov3_num_keys": len(dinov3_state),
        "merged_num_keys": len(merged_state),
    }
