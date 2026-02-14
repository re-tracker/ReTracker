"""Small utilities for SLAM streaming pipelines."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Generic, Iterator, TypeVar


T = TypeVar("T")


@dataclass
class FrameBuffer(Generic[T]):
    """A bounded buffer of frames keyed by frame id.

    The buffer keeps frames ordered by `frame_id` and evicts the oldest (smallest
    `frame_id`) when capacity is exceeded.
    """

    capacity: int
    frames: "OrderedDict[int, T]" = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {self.capacity}")

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[tuple[int, T]]:
        return iter(self.frames.items())

    def add(self, frame_id: int, frame: T) -> None:
        """Add a frame and evict if needed."""
        self.frames[frame_id] = frame
        # Keep deterministic ordering by frame id.
        self.frames = OrderedDict(sorted(self.frames.items(), key=lambda kv: kv[0]))
        while len(self.frames) > self.capacity:
            self.frames.popitem(last=False)

    def get(self, frame_id: int) -> T | None:
        return self.frames.get(frame_id, None)

    def get_future_frames(self, frame_id: int, num_frames: int) -> list[T]:
        """Return up to `num_frames` frames strictly after `frame_id`."""
        if num_frames <= 0:
            return []
        out: list[T] = []
        for k, v in self.frames.items():
            if k <= frame_id:
                continue
            out.append(v)
            if len(out) >= num_frames:
                break
        return out

