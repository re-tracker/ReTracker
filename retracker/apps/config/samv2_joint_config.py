"""Configuration for the SAMv2(SAM2) + ReTracker joint segmentation app."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import json

import yaml

from .base_config import VideoConfig, ModelConfig, VisualizationConfig, OutputConfig


@dataclass
class Sam2Config:
    """SAM2 model + inference configuration."""

    # SAM2 hydra config (relative to SAM2 package config module).
    # Examples:
    # - configs/sam2/sam2_hiera_s.yaml
    # - configs/sam2.1/sam2.1_hiera_s.yaml
    model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml"

    # Local checkpoint path (recommended for offline).
    ckpt_path: Optional[str] = None

    # Device string passed to SAM2 (e.g. "cuda", "cuda:0", "cpu").
    device: str = "cuda"

    # Automatic mask generator knobs (frame 0).
    amg_points_per_side: int = 32
    amg_pred_iou_thresh: float = 0.8
    amg_stability_score_thresh: float = 0.95

    # Video predictor knobs.
    offload_video_to_cpu: bool = True
    offload_state_to_cpu: bool = False


@dataclass
class FusionConfig:
    """Joint fusion + reseed logic configuration."""

    num_query_points: int = 100
    query_strategy: str = "segmentation_fps"  # "segmentation" | "segmentation_fps" | "sift"
    num_neg_points: int = 0  # Optional background points for leakage detection.
    neg_box_pad: int = 20
    neg_min_dist_px: int = 5
    neg_leak_thr: float = 0.2
    neg_leak_weight: float = 0.5

    # ReTracker visibility score filtering.
    vis_score_thr: float = 0.5

    # RANSAC reliability gate.
    ransac_thresh_px: float = 3.0
    min_inliers: int = 20

    # Point support vs mask (frame-level).
    support_thr: float = 0.6

    # Safe-fusion gate: if SAM2 mask already agrees with points (support above
    # this threshold) and no leakage/missing is detected, keep the baseline.
    fuse_support_thr: float = 0.9

    # Minimum support required to trust a point-warp prior mask.
    prior_support_thr: float = 0.9

    # Area-based leak/missing detection (relative to the selected prior).
    leak_area_ratio_thr: float = 1.6
    miss_area_ratio_thr: float = 0.6

    # Candidate scoring: penalize deviation from prior area.
    score_area_weight: float = 0.12
    # Candidate scoring: penalize deviation from SAM2 baseline.
    score_change_weight: float = 0.05
    # Only switch away from baseline if score improves by this margin.
    score_switch_margin: float = 0.02

    # Mask post-processing.
    close_ks: int = 0
    open_ks: int = 0
    min_area: int = 0

    # Connected component filtering: keep CCs with >= this many supporting points.
    cc_min_points: int = 1
    cc_mode: str = "filter"  # "filter" | "select"
    cc_max_dist_px: float = 15.0

    # Use a warped previous joint mask as a *prior*.
    #
    # This can help recover when SAM2 propagation drops parts of the object, but it can
    # also introduce false positives if the warp is inaccurate. Keep it configurable
    # for ablations and dataset-specific tuning.
    enable_warp_or: bool = True
    enable_warp_and: bool = True
    warp_and_area_ratio_thr: float = 1.2
    enable_warp_init: bool = True
    # Treat as "missing" if prior support beats baseline by this margin.
    prior_gain_thr: float = 0.02

    # Point-bbox gating: crop masks when SAM2 leaks far away from points.
    enable_point_bbox_crop: bool = False
    point_bbox_pad: int = 10
    bbox_crop_ratio_thr: float = 1.3

    # Point-distance gating: keep only pixels near tracked points.
    enable_point_dist_gate: bool = False
    point_dist_thr_px: float = 25.0

    # Optional: per-frame SAM2 *image predictor* refinement driven by tracked points.
    #
    # This is slower than pure SAM2 video propagation, but can tighten masks when
    # propagation leaks (e.g. adding false positives) while staying consistent with
    # tracked points.
    enable_image_refine: bool = False
    image_refine_every: int = 1
    image_refine_support_gain: float = 0.05
    image_refine_support_drop_tol: float = 0.02
    image_refine_area_ratio: float = 0.95

    # Reseed (SAM2 image predictor) when support collapses.
    enable_reseed: bool = True
    max_refines: int = 3
    cooldown_frames: int = 5

    # Prompts for reseed.
    reseed_k_pos: int = 8
    reseed_k_neg: int = 8
    reseed_box_pad: int = 10

    # Candidate selection between multiple SAM2 masks (higher = trust points more).
    reseed_alpha: float = 0.7


@dataclass
class Samv2JointConfig:
    """Top-level config for `retracker apps samv2_joint`."""

    video_path: Optional[str] = None

    # Sub-configs
    video: VideoConfig = field(default_factory=VideoConfig)
    retracker: ModelConfig = field(default_factory=ModelConfig)
    sam2: Sam2Config = field(default_factory=Sam2Config)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=lambda: OutputConfig(output_dir="./outputs/samv2_joint"))

    @classmethod
    def from_yaml(cls, path: str) -> "Samv2JointConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "Samv2JointConfig":
        video_data = data.pop("video", {})
        retracker_data = data.pop("retracker", data.pop("model", {}))
        sam2_data = data.pop("sam2", {})
        fusion_data = data.pop("fusion", {})
        vis_data = data.pop("visualization", {})
        out_data = data.pop("output", {})

        return cls(
            **data,
            video=VideoConfig(**video_data),
            retracker=ModelConfig(**retracker_data),
            sam2=Sam2Config(**sam2_data),
            fusion=FusionConfig(**fusion_data),
            visualization=VisualizationConfig(**vis_data),
            output=OutputConfig(**out_data),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_yaml(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def __str__(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
