"""Optional SAMv2 (Meta SAM2) integration for ReTracker apps.

This module must remain importable even when SAM2 is not installed.
All SAM2 imports happen lazily inside methods.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Tuple

import numpy as np


def _missing_sam2_error() -> ModuleNotFoundError:
    return ModuleNotFoundError(
        "SAM2 is not installed.\n"
        "Install the optional extension env:\n"
        "  bash third_party/extensions/samv2/setup.sh\n"
        "  bash third_party/extensions/samv2/setup_env.sh\n"
        "Then run with:\n"
        "  conda run -n samv2_retracker_env python -m retracker apps ...\n"
    )


@dataclass
class Sam2VideoSegmenterConfig:
    ckpt_path: Optional[str] = None
    model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml"
    device: str = "cuda"

    # Automatic mask generation knobs (frame 0).
    amg_points_per_side: int = 32
    amg_pred_iou_thresh: float = 0.8
    amg_stability_score_thresh: float = 0.95

    # Video predictor knobs.
    offload_video_to_cpu: bool = True
    offload_state_to_cpu: bool = False

    # When providing corrections (reseed) after initial propagation, treat all corrected
    # frames as conditioning frames so the correction can propagate forward robustly.
    add_all_frames_to_correct_as_cond: bool = True


class Sam2VideoSegmenter:
    """Thin wrapper around SAM2 video segmentation APIs (lazy import)."""

    def __init__(self, cfg: Sam2VideoSegmenterConfig):
        self.cfg = cfg
        self._video_predictor: Any | None = None
        self._image_predictor: Any | None = None

    def _import_sam2(self) -> Any:
        try:
            import sam2  # type: ignore
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise _missing_sam2_error() from exc
        return sam2

    @contextlib.contextmanager
    def _inference_context(self) -> Iterator[None]:
        """Best-effort torch inference/autocast context."""
        import torch

        with torch.inference_mode():
            if str(self.cfg.device).startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    yield
            else:
                yield

    def _require_ckpt(self) -> str:
        if self.cfg.ckpt_path:
            return self.cfg.ckpt_path
        raise FileNotFoundError(
            "SAM2 checkpoint not set.\n"
            "Set `sam2.ckpt_path` in your config (recommended: weights/sam2/<ckpt>.pt)\n"
            "or download a checkpoint via:\n"
            "  SAM2_CKPT_URL=... bash third_party/extensions/samv2/setup.sh\n"
        )

    def _build_video_predictor(self) -> Any:
        _ = self._import_sam2()
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        hydra_overrides_extra: list[str] = []
        if self.cfg.add_all_frames_to_correct_as_cond:
            hydra_overrides_extra.append("++model.add_all_frames_to_correct_as_cond=true")

        predictor = build_sam2_video_predictor(
            config_file=self.cfg.model_cfg,
            ckpt_path=self._require_ckpt(),
            device=self.cfg.device,
            hydra_overrides_extra=hydra_overrides_extra,
        )
        return predictor

    def video_predictor(self) -> Any:
        if self._video_predictor is None:
            self._video_predictor = self._build_video_predictor()
        return self._video_predictor

    def image_predictor(self) -> Any:
        if self._image_predictor is None:
            _ = self._import_sam2()
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

            self._image_predictor = SAM2ImagePredictor(self.video_predictor())
        return self._image_predictor

    def auto_segment_first_frame(self, frame_rgb_uint8: np.ndarray) -> list[np.ndarray]:
        """Return candidate boolean masks for frame 0.

        Args:
            frame_rgb_uint8: (H, W, 3) uint8 RGB image
        """
        _ = self._import_sam2()
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore

        amg = SAM2AutomaticMaskGenerator(
            self.video_predictor(),
            points_per_side=int(self.cfg.amg_points_per_side),
            pred_iou_thresh=float(self.cfg.amg_pred_iou_thresh),
            stability_score_thresh=float(self.cfg.amg_stability_score_thresh),
            output_mode="binary_mask",
        )

        with self._inference_context():
            recs = amg.generate(frame_rgb_uint8)

        masks: list[np.ndarray] = []
        for rec in recs:
            seg = rec.get("segmentation")
            if seg is None:
                continue
            masks.append(np.asarray(seg).astype(bool))
        return masks

    def init_state(self, *, video_path: str) -> Any:
        """Create a fresh SAM2 inference state for a video (mp4 or JPEG folder)."""
        with self._inference_context():
            state = self.video_predictor().init_state(
                video_path=video_path,
                offload_video_to_cpu=bool(self.cfg.offload_video_to_cpu),
                offload_state_to_cpu=bool(self.cfg.offload_state_to_cpu),
                async_loading_frames=False,
            )
        return state

    def add_new_mask(self, *, state: Any, frame_idx: int, obj_id: int, mask_bool: np.ndarray) -> Any:
        """Add/replace a mask prompt on a frame, returning SAM2's immediate output."""
        with self._inference_context():
            return self.video_predictor().add_new_mask(
                inference_state=state,
                frame_idx=int(frame_idx),
                obj_id=int(obj_id),
                mask=np.asarray(mask_bool).astype(bool),
            )

    def propagate_in_video(self, *, state: Any, start_frame_idx: Optional[int] = None) -> Iterator[Tuple[int, list[int], Any]]:
        """Yield (frame_idx, obj_ids, mask_logits) from SAM2 propagation."""
        with self._inference_context():
            yield from self.video_predictor().propagate_in_video(
                inference_state=state,
                start_frame_idx=None if start_frame_idx is None else int(start_frame_idx),
            )

    def predict_image_logits(
        self,
        *,
        frame_rgb_uint8: np.ndarray,
        point_coords: Optional[np.ndarray] = None,
        point_labels: Optional[np.ndarray] = None,
        box_xyxy: Optional[np.ndarray] = None,
        multimask_output: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run SAM2 image predictor on a frame, returning (mask_logits[C,H,W], pred_iou[C])."""
        pred = self.image_predictor()
        with self._inference_context():
            pred.set_image(frame_rgb_uint8)
            masks_logits, ious, _ = pred.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_xyxy,
                multimask_output=bool(multimask_output),
                return_logits=True,
                normalize_coords=True,
            )
        return np.asarray(masks_logits), np.asarray(ious)

    def propagate(
        self,
        *,
        video_path: str,
        init_mask: np.ndarray,
        init_frame_idx: int = 0,
    ) -> np.ndarray:
        """Propagate an initial mask across a video, returning (T, H, W) boolean masks."""
        state = self.init_state(video_path=video_path)
        obj_id = 1
        self.add_new_mask(state=state, frame_idx=init_frame_idx, obj_id=obj_id, mask_bool=init_mask)

        num_frames = int(state["num_frames"])
        h = int(state["video_height"])
        w = int(state["video_width"])
        out = np.zeros((num_frames, h, w), dtype=bool)

        for frame_idx, obj_ids, mask_logits in self.propagate_in_video(state=state):
            try:
                i = list(obj_ids).index(obj_id)
            except ValueError:
                continue
            # mask_logits: (num_obj, H, W) torch tensor
            mask_i = (mask_logits[i] > 0.0).detach().cpu().numpy()
            out[int(frame_idx)] = mask_i.astype(bool)

        return out
