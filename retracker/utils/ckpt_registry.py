from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from retracker.contracts.interfaces import ResolvedCheckpoint


DEFAULT_REGISTRY_CONFIG = Path("retracker/configs/checkpoints_latest.yaml")


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__).resolve()).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "retracker").is_dir():
            return parent
    return Path.cwd().resolve()


def _is_alias_like(value: str) -> bool:
    if not value:
        return False
    value = value.strip()
    if value.startswith(("/", "./", "../", "~")):
        return False
    if ":" in value and not value.startswith("latest"):
        return False
    lowered = value.lower()
    if lowered.endswith((".ckpt", ".pth", ".pt")):
        return False
    return True


def _abspath_no_symlink(path: Path) -> Path:
    """Return absolute path without resolving symlink targets."""
    return Path(os.path.abspath(str(path)))


@dataclass
class CheckpointRegistry:
    schema_version: str
    aliases: dict[str, dict[str, Any]]
    config_path: Path

    @classmethod
    def load(cls, config_path: Path | None = None, *, project_root: Path | None = None) -> "CheckpointRegistry":
        root = (project_root or find_project_root()).resolve()
        cfg_path = (config_path or (root / DEFAULT_REGISTRY_CONFIG)).resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Checkpoint registry config not found: {cfg_path}")

        cfg = OmegaConf.load(str(cfg_path))
        schema_version = str(cfg.get("schema_version", "1"))
        raw_aliases = cfg.get("aliases") or {}
        aliases: dict[str, dict[str, Any]] = {}
        for key, value in raw_aliases.items():
            aliases[str(key)] = OmegaConf.to_container(value, resolve=True)  # type: ignore[arg-type]

        return cls(schema_version=schema_version, aliases=aliases, config_path=cfg_path)

    def has_alias(self, alias: str) -> bool:
        return alias in self.aliases

    def resolve(
        self,
        checkpoint: str | Path,
        *,
        dino_companion: str | Path | None = None,
        project_root: Path | None = None,
    ) -> ResolvedCheckpoint:
        root = (project_root or self.config_path.parents[2]).resolve()
        checkpoint_s = str(checkpoint)

        resolved_from_alias: str | None = None
        metadata: dict[str, Any] = {
            "registry_schema_version": self.schema_version,
            "registry_path": str(self.config_path),
        }

        entry: dict[str, Any] | None = None
        if _is_alias_like(checkpoint_s) and checkpoint_s in self.aliases:
            resolved_from_alias = checkpoint_s
            entry = self.aliases[checkpoint_s]
            checkpoint_s = str(entry.get("path", checkpoint_s))
            metadata["variant"] = entry.get("variant")
            metadata["version"] = entry.get("version")
            metadata["download_url"] = entry.get("download_url")

        main_path = Path(checkpoint_s).expanduser()
        if not main_path.is_absolute():
            main_path = _abspath_no_symlink(root / main_path)
        else:
            main_path = _abspath_no_symlink(main_path)

        companion_path: Path | None = None
        if dino_companion is not None:
            companion_path = Path(str(dino_companion)).expanduser()
            if not companion_path.is_absolute():
                companion_path = _abspath_no_symlink(root / companion_path)
            else:
                companion_path = _abspath_no_symlink(companion_path)
        elif entry is not None and entry.get("companion"):
            candidate = Path(str(entry.get("companion"))).expanduser()
            if not candidate.is_absolute():
                candidate = _abspath_no_symlink(root / candidate)
            else:
                candidate = _abspath_no_symlink(candidate)
            companion_path = candidate

        return ResolvedCheckpoint(
            main=main_path,
            companion=companion_path,
            resolved_from_alias=resolved_from_alias,
            metadata=metadata,
        )


def resolve_checkpoint(
    checkpoint: str | Path,
    *,
    dino_companion: str | Path | None = None,
    project_root: Path | None = None,
    registry_config_path: Path | None = None,
) -> ResolvedCheckpoint:
    registry = CheckpointRegistry.load(config_path=registry_config_path, project_root=project_root)
    return registry.resolve(
        checkpoint,
        dino_companion=dino_companion,
        project_root=project_root,
    )
