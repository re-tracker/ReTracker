"""SLAM-related utilities and pipelines.

This subpackage is intentionally lightweight:
- Do not import heavy optional deps (e.g. cv2) at import time.
- Keep small building blocks importable for unit tests and reuse.
"""

from __future__ import annotations

__all__ = [
    "config",
    "frame_buffer",
    "tracklet",
]

