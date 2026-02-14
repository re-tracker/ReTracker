from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Capability(str, Enum):
    """Stable capability keys for adapters and checkpoints.

    Keep capability keys additive and backward-compatible.
    """

    MATCHING = "matching"
    TRACKING = "tracking"
    MULTIVIEW = "multiview"
    STREAMING = "streaming"
    JOINT_VIDEO_FORWARD = "joint_video_forward"
    HIGHRES_INFERENCE = "highres_inference"


@dataclass(frozen=True)
class CapabilitySet:
    """Normalized capability container used in compatibility checks."""

    values: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_iterable(cls, values: list[str] | tuple[str, ...] | set[str] | frozenset[str]) -> "CapabilitySet":
        normalized = frozenset(str(v).strip() for v in values if str(v).strip())
        return cls(values=normalized)

    def supports(self, capability: Capability | str) -> bool:
        return str(capability) in self.values

    def is_superset_of(self, other: "CapabilitySet") -> bool:
        return self.values.issuperset(other.values)

