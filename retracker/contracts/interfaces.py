from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from retracker.contracts.capabilities import CapabilitySet


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Canonical checkpoint resolution result.

    - `main`: mandatory model checkpoint path
    - `companion`: optional companion checkpoint (e.g. DINOv3 split)
    - `resolved_from_alias`: stable alias used for resolution, if any
    - `metadata`: free-form metadata for audit logs
    """

    main: Path
    companion: Path | None = None
    resolved_from_alias: str | None = None
    metadata: dict[str, Any] | None = None


class ModelAdapterProtocol(Protocol):
    """Stable adapter protocol for model backends."""

    @property
    def api_version(self) -> str: ...

    @property
    def capabilities(self) -> CapabilitySet: ...


class DataAdapterProtocol(Protocol):
    """Stable adapter protocol for data sources."""

    @property
    def api_version(self) -> str: ...

    @property
    def capabilities(self) -> CapabilitySet: ...


class CheckpointResolverProtocol(Protocol):
    """Stable protocol for checkpoint alias/path resolution."""

    schema_version: str

    def resolve(
        self,
        checkpoint: str | Path,
        *,
        dino_companion: str | Path | None = None,
    ) -> ResolvedCheckpoint: ...

