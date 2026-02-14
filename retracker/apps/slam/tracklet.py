"""Tracklet bookkeeping for minimal SLAM pipelines.

The goal of this module is to keep tracklet lifecycle logic importable without
heavy optional dependencies. It is intentionally small and unit-test friendly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal

import numpy as np


TrackletStatus = Literal["active", "lost", "retired"]


@dataclass
class Tracklet:
    id: int
    anchor_kf_id: int
    anchor_position: np.ndarray
    inverse_depth: float
    inverse_depth_var: float
    # frame_id -> (position_xy, visibility, occlusion)
    predictions: Dict[int, tuple[np.ndarray, float, float]] = field(default_factory=dict)
    status: TrackletStatus = "active"
    lost_count: int = 0


@dataclass
class TrackletManager:
    """Manage a set of tracklets and retire those that remain unobserved."""

    max_lost: int = 2
    tracklets: Dict[int, Tracklet] = field(default_factory=dict)

    def update_for_frame(self, frame_id: int) -> None:
        """Update tracklet state for a new frame.

        A tracklet is considered observed if it has a prediction entry for the
        current `frame_id`. Otherwise its `lost_count` is incremented. If the
        lost count exceeds `max_lost`, the tracklet is removed.
        """

        to_remove: list[int] = []
        for tid, tracklet in self.tracklets.items():
            if frame_id in tracklet.predictions:
                tracklet.lost_count = 0
                tracklet.status = "active"
                continue

            tracklet.lost_count += 1
            tracklet.status = "lost"
            if tracklet.lost_count > self.max_lost:
                tracklet.status = "retired"
                to_remove.append(tid)

        for tid in to_remove:
            self.tracklets.pop(tid, None)

