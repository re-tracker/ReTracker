from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np

from .lift import DepthSource


@dataclass(frozen=True)
class VipeArtifacts:
    """Paths for a single VIPE sequence under an output directory."""

    base_path: Path
    sequence: str

    @property
    def rgb_path(self) -> Path:
        return self.base_path / "rgb" / f"{self.sequence}.mp4"

    @property
    def pose_path(self) -> Path:
        return self.base_path / "pose" / f"{self.sequence}.npz"

    @property
    def intrinsics_path(self) -> Path:
        return self.base_path / "intrinsics" / f"{self.sequence}.npz"

    @property
    def depth_path(self) -> Path:
        return self.base_path / "depth" / f"{self.sequence}.zip"


def _load_indexed_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    inds = data["inds"].astype(np.int64)
    arr = data["data"]
    return inds, arr


def load_vipe_poses_c2w(npz_path: Path, *, num_frames: int) -> np.ndarray:
    """Load VIPE pose artifacts and densify to (T, 4, 4) by forward-filling."""
    inds, mats = _load_indexed_npz(npz_path)
    mats = mats.astype(np.float32)
    if mats.ndim != 3 or mats.shape[1:] != (4, 4):
        raise ValueError(f"Expected pose data shaped (N,4,4); got {mats.shape} from {npz_path}")

    poses = np.empty((num_frames, 4, 4), dtype=np.float32)
    poses[:] = np.eye(4, dtype=np.float32)[None]

    last = np.eye(4, dtype=np.float32)
    src = {int(i): mats[j] for j, i in enumerate(inds)}
    for t in range(num_frames):
        if t in src:
            last = src[t]
        poses[t] = last
    return poses


def load_vipe_intrinsics_fx_fy_cx_cy(npz_path: Path, *, num_frames: int) -> np.ndarray:
    """Load VIPE intrinsics artifacts and densify to (T, 4) by forward-filling."""
    inds, arr = _load_indexed_npz(npz_path)
    arr = arr.astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected intrinsics data shaped (N,4); got {arr.shape} from {npz_path}")

    intr = np.empty((num_frames, 4), dtype=np.float32)
    intr[:] = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)[None]

    last = intr[0].copy()
    src = {int(i): arr[j] for j, i in enumerate(inds)}
    for t in range(num_frames):
        if t in src:
            last = src[t]
        intr[t] = last
    return intr


class VipeDepthZipSource(DepthSource):
    """DepthSource backed by a VIPE `depth/<sequence>.zip` artifact (zipped EXR files)."""

    def __init__(self, zip_path: Path):
        self.zip_path = Path(zip_path)
        self._zip = zipfile.ZipFile(self.zip_path, "r")
        self._members = {int(name.split(".")[0]): name for name in self._zip.namelist() if name.endswith(".exr")}
        self._fallback_shape: tuple[int, int] | None = None

    def get_depth(self, frame_idx: int) -> np.ndarray:
        name = self._members.get(int(frame_idx))
        if name is None:
            raise KeyError(f"Depth for frame {frame_idx} not found in: {self.zip_path}")

        try:
            import OpenEXR  # type: ignore
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError(
                "OpenEXR",
                name="OpenEXR",
                msg=(
                    "Missing OpenEXR dependency required to read VIPE depth artifacts. "
                    "Install into your environment with: pip install OpenEXR"
                ),
            ) from exc

        with self._zip.open(name) as f:
            try:
                exr = OpenEXR.InputFile(f)
            except OSError:  # pragma: no cover - defensive: corrupted depth frame
                if self._fallback_shape is None:
                    raise
                h, w = self._fallback_shape
                return np.full((h, w), np.nan, dtype=np.float32)

            header = exr.header()
            dw = header["dataWindow"]
            w = int(dw.max.x - dw.min.x + 1)
            h = int(dw.max.y - dw.min.y + 1)
            self._fallback_shape = (h, w)

            (z_bytes,) = exr.channels(["Z"])
            depth = np.frombuffer(z_bytes, dtype=np.float16).reshape((h, w)).astype(np.float32)
            return depth

