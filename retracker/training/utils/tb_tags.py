from __future__ import annotations

import re

_FINE_EPE_ITER_RE = re.compile(r"^Fine/epe@iter_(\d+)$")
_FINE_PCK_RE = re.compile(r"^Fine/pck@(\d+)$")

_SCALAR_TAG_MAP = {
    # Losses
    "loss": "loss/total",
    "loss_c": "loss/coarse",
    "loss_c_certainty": "loss/coarse_certainty",
    "loss_f": "loss/fine",
    "loss_flow": "loss/flow",
    "loss_consistency": "loss/consistency",
    # Common training summaries
    "training_epoch_average": "debug/loss_epoch/avg",
    "training_epoch_max_loss": "debug/loss_epoch/max",
    "training_epoch_min_loss": "debug/loss_epoch/min",
    "training_epoch_std_loss": "debug/loss_epoch/std",
    "training_epoch_has_nan": "debug/loss_epoch/has_nan",
    "training_epoch_has_inf": "debug/loss_epoch/has_inf",
    "training_epoch_large_values": "debug/loss_epoch/large_values",
}


def normalize_tb_tag(tag: str, *, namespace: str) -> str:
    """Normalize project metric keys into a TensorBoard-friendly taxonomy.

    We keep the transformation minimal and backwards-friendly:
    - known keys (losses / fine metrics) are mapped into grouped paths
    - unknown keys keep their original slash structure, prefixed by `namespace/`
    """

    namespace = str(namespace).strip().strip("/")
    if not namespace:
        raise ValueError("namespace must be non-empty")

    raw = str(tag).strip().lstrip("/")
    if not raw:
        return namespace

    if raw.startswith(f"{namespace}/"):
        return raw

    mapped = _SCALAR_TAG_MAP.get(raw)
    if mapped is not None:
        return f"{namespace}/{mapped}"

    if raw == "Fine/epe":
        return f"{namespace}/metrics/fine/epe"

    m = _FINE_EPE_ITER_RE.match(raw)
    if m:
        return f"{namespace}/metrics/fine/epe/iter_{m.group(1)}"

    m = _FINE_PCK_RE.match(raw)
    if m:
        return f"{namespace}/metrics/fine/pck/{m.group(1)}px"

    # Default: preserve any existing slash hierarchy.
    return f"{namespace}/{raw}"
