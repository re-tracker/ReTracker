"""Configuration dataclasses for SLAM apps.

This module must stay lightweight and avoid importing optional heavy
dependencies (e.g. OpenCV) at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SlamVideoConfig:
    """Minimal config for the `retracker.apps.slam_video` entrypoint."""

    video_path: str | Path | None = None
    output_dir: str | Path = Path("./outputs/slam")
    device: str = "auto"

