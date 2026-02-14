import torch
import torch.nn as nn

from .backbone import build_backbone, build_dino_backbone
from .modules.coarse_matching import CoarseMatching_CLS_selected
from .modules.joint_dino_global_attention import JointDinoGlobalAttention
from .modules.pips_refinement import MatchesRefinement
from .modules.temporal_fusion import TemporalFusion
from .modules.transformer import TransformerDecoder
from .utils.dino_encoder import DinoEncoder
from .utils.kernel_functions import CosKernel
from .utils.mem_manager.memorymanager import MemoryManager
from .utils.position_encoding import PositionEncoding1D


def apply_sequence_mode_defaults(config):
    mode = str(config.get("sequence_mode", "online")).lower().replace("-", "_")
    if mode == "offline":
        mode = "sliding_window"

    if mode != "sliding_window":
        return config

    config["use_joint_video_forward"] = True
    config["joint_video_forward_frames"] = int(config.get("joint_video_forward_frames", 12))
    config["joint_video_forward_sliding"] = True
    config["joint_video_forward_overlap"] = float(config.get("joint_video_forward_overlap", 0.5))

    pips_cfg = config.get("pips_refinement", {})
    pips_cfg["multi_frame_decoder"] = True
    pips_cfg["multi_frame_decoder_mode"] = str(
        pips_cfg.get("multi_frame_decoder_mode", "hybrid")
    )
    pips_cfg["hybrid_temporal_fusion_weight"] = float(
        pips_cfg.get("hybrid_temporal_fusion_weight", 1.0)
    )
    config["pips_refinement"] = pips_cfg
    config["multi_frame_decoder"] = True
    return config


class ReTrackerBase(nn.Module):
    def __init__(self, config):
        super().__init__()

        config = apply_sequence_mode_defaults(config)

        # config
        self.config = config
        self.chn_d = config["chn_d"]
        self.chn_c = config["chn_c"]
        self.chn_f = config["chn_f"]
        self.corr_num_levels = config["pips_refinement"]["corr_num_levels"]

        # Modules
        self.K = CosKernel(T=0.2)
        self.mem_manager = MemoryManager(config["memory_manager"])
        self._build_backbone(config)
        self._build_global_roma(config)
        self.matches_refinement = MatchesRefinement(
            self.mem_manager,
            "pips",
            use_last_mem=False,
            config=config["pips_refinement"],
        )

    def load_state_dict(self, state_dict, strict: bool = True):
        """Load a checkpoint, auto-adapting to lightweight checkpoints when needed.

        The public model zoo includes a lightweight checkpoint variant that uses:
        - `pips_refinement.fine_dims=[128,128,128]` (feature projection)
        - `HybridDenseDecoder.shared_kv=True` (no `value_proj` in patch_head)

        Older scripts sometimes call `model.load_state_dict()` directly on a Lightning
        checkpoint whose keys are prefixed with `matcher.`. We strip that prefix here
        for robustness.
        """
        if state_dict is None:
            return super().load_state_dict(state_dict, strict=strict)

        state_dict = dict(state_dict)
        if any(k.startswith("matcher.") for k in state_dict):
            state_dict = {
                (k.removeprefix("matcher.") if k.startswith("matcher.") else k): v
                for k, v in state_dict.items()
            }

        self._maybe_patch_light_checkpoint(state_dict)
        return super().load_state_dict(state_dict, strict=strict)

    def _maybe_patch_light_checkpoint(self, state_dict: dict) -> None:
        """Detect light checkpoints and rebuild refinement module if required."""
        has_feature_projectors = any(
            k.startswith("matches_refinement.feature_projectors.") for k in state_dict
        )
        if not has_feature_projectors:
            return

        dims = []
        for idx, fallback in [(0, 128), (1, 128)]:
            w_key = f"matches_refinement.feature_projectors.{idx}.weight"
            if w_key in state_dict and hasattr(state_dict[w_key], "shape"):
                dims.append(int(state_dict[w_key].shape[0]))
            else:
                dims.append(int(fallback))
        dims.append(int(getattr(self, "chn_f", 128)))
        fine_dims = [int(x) for x in dims]

        def _infer_shared_kv(level: str) -> bool:
            key = f"matches_refinement.troma_flow_{level}.patch_head.value_proj.weight"
            return key not in state_dict

        shared_kv = {lvl: _infer_shared_kv(lvl) for lvl in ("16x", "8x", "2x")}

        current_fine_dims = getattr(self.matches_refinement, "fine_dims", None)
        if current_fine_dims is not None:
            try:
                current_fine_dims = [int(x) for x in current_fine_dims]
            except Exception:
                current_fine_dims = None

        needs_rebuild = current_fine_dims != fine_dims
        if not needs_rebuild:
            try:
                for lvl in ("16x", "8x", "2x"):
                    patch_head = getattr(
                        getattr(self.matches_refinement, f"troma_flow_{lvl}"), "patch_head"
                    )
                    if bool(getattr(patch_head, "shared_kv", False)) != bool(shared_kv[lvl]):
                        needs_rebuild = True
                        break
            except Exception:
                needs_rebuild = True

        if not needs_rebuild:
            return

        pips_cfg = self.config["pips_refinement"]
        pips_cfg["fine_dims"] = fine_dims
        troma_blocks = (
            pips_cfg.get("troma_blocks", {})
            if hasattr(pips_cfg, "get")
            else pips_cfg["troma_blocks"]
        )
        for lvl, use_shared_kv in shared_kv.items():
            key = f"troma_{lvl}"
            if key in troma_blocks:
                troma_blocks[key]["shared_kv"] = bool(use_shared_kv)

        self.matches_refinement = MatchesRefinement(
            self.mem_manager,
            "pips",
            use_last_mem=False,
            config=pips_cfg,
        )
        self.matches_refinement.train(self.training)

    def forward(self, data):
        raise NotImplementedError

    def _build_backbone(self, config):
        """Build backbone(s). When using DINOv3, only one backbone is needed."""
        # Auto-configure backbone_type based on dino_version if provided
        dino_version = config.get("dino_version", None)
        if dino_version:
            if dino_version == "v3":
                config["backbone_type"] = "DINOv3"
            elif dino_version == "v2":
                config["backbone_type"] = "ResNetFPN"
            else:
                raise ValueError(f"Unknown dino_version: {dino_version}. Must be 'v2' or 'v3'")

        self.backbone_type = config.get("backbone_type", "ResNetFPN")
        self.use_dinov3 = self.backbone_type == "DINOv3"

        if self.use_dinov3:
            # DINOv3 can output all levels (16x, 8x, 2x), so we only need one backbone
            self.backbone = build_backbone(config)
            self.dino_backbone = None  # Not needed when using DINOv3
        else:
            # Traditional setup: separate backbone for CNN features and DINO features
            self.backbone = build_backbone(config)
            self.dino_backbone = build_dino_backbone(config)

    def _build_global_roma(self, config):
        """build global tracking module"""
        self.dino_encoder = DinoEncoder(config["dino_encoder"])
        self.pos_conv = torch.nn.Conv2d(2, config.dino.d_model, 1, 1)
        self.decoder_coarse_pos_encoding = PositionEncoding1D(config.coarse.d_model)
        self.dino_decoder = TransformerDecoder(config.dino_decoder)
        # Optional multi-frame global attention over DINO 16x tokens.
        # Backward compatible: default is disabled, and gate is initialized to 0 (identity).
        self.joint_dino_global_attn = JointDinoGlobalAttention(
            d_model=int(config.dino.d_model),
            config=getattr(config, "joint_dino_global_attention", None),
        )

        ### TYPE3 mlp decoder
        self.cls_decoder = nn.Sequential(
            nn.LayerNorm(config.dino_decoder.d_model),
            nn.Linear(config.dino_decoder.d_model, config.dino_decoder.d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.dino_decoder.d_model, config.cls_decoder.num_classes + 1),
        )

        for m in self.cls_decoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        last_layer = self.cls_decoder[-1]
        nn.init.normal_(last_layer.weight, std=0.01)

        self.certainty_decoder = nn.Linear(config.dino_decoder.d_model, 1)
        self.occlusion_decoder = nn.Linear(config.dino_decoder.d_model, 1)
        self.temporal_attn = TemporalFusion(
            config.temporal_fusion_dino, config.chn_d, module_id="dino"
        )
        self.coarse_matching_by_cls = CoarseMatching_CLS_selected(config["coarsematching_cls"])
