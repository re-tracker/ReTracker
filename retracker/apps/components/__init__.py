"""App-level optional components.

These are higher-level building blocks used by runnable apps (e.g. detection,
segmentation). They are intentionally separate from `retracker.models.*` to
avoid confusing app components with neural network modules.
"""

from .sam2 import Sam2VideoSegmenter, Sam2VideoSegmenterConfig

__all__ = [
    "Sam2VideoSegmenter",
    "Sam2VideoSegmenterConfig",
]
