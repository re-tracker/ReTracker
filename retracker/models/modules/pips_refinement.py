"""given queries feat, coarse matches, refine matches by PIPs;

v1.0 change forward api
"""

import copy
import logging
import math

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch.utils.checkpoint import checkpoint

from retracker.models.modules.roma_decoder import (
    F0RefinementBlock,
    ROMATransformerDecoder3,
)
from retracker.models.utils.kernel_functions import CosKernel
from retracker.models.utils.local_crop import LocalCrop
from retracker.models.utils.mem_manager.memorymanager import MemoryManager
from retracker.models.utils.group_prior import (
    apply_affine,
    build_local_grid,
    build_spatial_bias,
    fit_affine_irls,
)
from retracker.models.utils.misc import (
    get_pos_enc,
    random_erase_patch,
)
from retracker.utils.profiler import global_profiler


logger = logging.getLogger(__name__)


class MatchesRefinement(nn.Module):
    def __init__(
        self,
        mem_manager: MemoryManager,
        mem_dict_name: str,
        use_last_mem: bool,
        config: dict,
    ):
        super().__init__()
        # cfg
        self.config = config
        # Activation checkpointing trades compute for memory. It can help avoid
        # OOMs when refining long clips, but it slows training because it
        # re-runs the TROMA blocks in backward.
        self.use_checkpointing = bool(config.get("use_checkpointing", True))
        compile_cfg = config.get("torch_compile", {}) or {}
        self.torch_compile_enable = bool(compile_cfg.get("enable", False))
        self.torch_compile_mode = str(compile_cfg.get("mode", "reduce-overhead"))
        self.torch_compile_fullgraph = bool(compile_cfg.get("fullgraph", False))
        # Avoid unconditional `.clone()` copies unless torch.compile is enabled.
        self._clone_troma_outputs = bool(self.torch_compile_enable and not self.use_checkpointing)
        self.use_randomwalk = config["use_randomwalk"]
        self.multi_frame_decoder = bool(config.get("multi_frame_decoder", False))
        self.decode_all_frames_use_long_memory = bool(
            config.get("decode_all_frames_use_long_memory", True)
        )
        self.decode_all_frames_long_memory_frames = int(
            config.get("decode_all_frames_long_memory_frames", 2)
        )
        self.pass_info_between_lvls = config["pass_info_between_lvls"]
        self.pips_iter_num = config["pips_iter_num"]
        self.causal_context_num = config["causal_context_num"]
        self.causal_memory_size = config.get("causal_memory_size", 32)  # Memory size for inference
        self.corr_radius = config["corr_radius"]  # 3
        self.corr_num_levels = config["corr_num_levels"]
        self.fine_dims = config["fine_dims"]
        self.mem_manager = mem_manager
        self.mem_dict_name = mem_dict_name
        self.use_last_mem = use_last_mem

        self.hidden_dim = config["hidden_dims"]
        self.window_size = config["window_size"]
        self.jitter_aug = config["jitter_aug"]
        self.jitter_list = config["jitter_list"]
        self.chn_c = 256
        self.chn_f = 128

        self.K = CosKernel(T=0.2)
        self.W = self.corr_radius * 2 + 1
        self.use_abs_pos_pe = config["use_abs_pos_pe"]
        self.pe_dim = (
            config["pe_dim"] * 1 if not self.use_abs_pos_pe else config["pe_dim"] * 2
        )  # 64
        self.flow_dim = config["flow_dim"]  # 64

        # Project features to lower dimension for efficiency
        self.input_feature_dims = [384, 256, 128]
        self.target_feature_dims = self.fine_dims  # [128, 128, 128]
        if self.fine_dims is not None:
            self.feature_projectors = nn.ModuleList(
                [
                    nn.Conv2d(in_dim, out_dim, kernel_size=1)
                    if in_dim != out_dim
                    else nn.Identity()
                    for in_dim, out_dim in zip(self.input_feature_dims, self.target_feature_dims)
                ]
            )

            # Update level dimensions to reflect projected features
            # All levels now use the target dimension (e.g., 128) + PE + Flow
            lvls_dim = [dim + self.pe_dim + self.flow_dim for dim in self.target_feature_dims]
        else:
            lvls_dim = [384 + self.pe_dim, 256 + self.pe_dim, 128 + self.pe_dim]

        self.local_crop = LocalCrop(
            corr_num_levels=self.corr_num_levels, corr_radius=self.corr_radius
        )

        # ------------------------------------------------------------------
        # Optional geometric group prior (disabled by default for compatibility)
        # ------------------------------------------------------------------
        group_prior_cfg = config.get("group_prior", {}) or {}
        self.group_prior_enable = bool(group_prior_cfg.get("enable", False))
        apply_levels = group_prior_cfg.get("apply_levels", [2])
        if isinstance(apply_levels, int):
            apply_levels = [apply_levels]
        self.group_prior_apply_levels = [int(x) for x in apply_levels]

        self.group_prior_anchor_level = int(group_prior_cfg.get("anchor_level", 1))
        self.group_prior_alpha_level = int(group_prior_cfg.get("alpha_level", 2))

        self.group_prior_anchors_topk = int(group_prior_cfg.get("anchors_topk", 128))
        self.group_prior_irls_iters = int(group_prior_cfg.get("irls_iters", 3))
        self.group_prior_huber_delta = float(group_prior_cfg.get("huber_delta", 8.0))
        self.group_prior_reg = float(group_prior_cfg.get("reg", 1e-3))

        self.group_prior_bias_sigma = float(group_prior_cfg.get("bias_sigma", 1.5))
        self.group_prior_bias_strength = float(group_prior_cfg.get("bias_strength", 2.0))
        self.group_prior_score_eps = float(group_prior_cfg.get("score_eps", 1e-6))

        local_grid = build_local_grid(self.W, device=torch.device("cpu"), dtype=torch.float32)
        self.register_buffer("group_prior_local_grid", local_grid, persistent=False)

        self.augment_config = config.get("augment_config", {})
        # patch augmentation
        self.p_augment = self.augment_config.get("p_augment", 0)
        self.p_zero_mask = self.augment_config.get("p_zero_mask", 0)
        self.p_replace_mask = self.augment_config.get("p_replace_mask", 0)
        # patch erase augmentation
        self.use_patch_erase_aug = self.augment_config.get("use_patch_erase_aug", False)
        self.patch_erase_p = self.augment_config.get("patch_erase_p", 0)
        self.use_prior_jitter_aug = self.augment_config.get("use_prior_jitter_aug", False)
        self._build_troma_blocks(config, lvls_dim)
        self._maybe_torch_compile_troma_blocks()
        if config["use_patch_cross_attn"]:
            self.cross_attn = nn.ModuleList(
                [
                    copy.deepcopy(F0RefinementBlock(dim=lvls_dim[i] - self.pe_dim))
                    for i in range(self.corr_num_levels)
                ]
            )

    def forward(
        self,
        data,
        feat0_pym_list,
        feat1_pym_list,
        warped_feat1_pym_list,
        is_get_causal_context=True,
        always_use_warped=False,
        decode_all_frames=False,
    ):
        ## 0. get variables
        bz = data["queries"].shape[0]
        hw_i, hw_d, hw_f = data["hw_i"], data["hw0_d"], data["hw0_f"]
        hw_c = data["hw0_c"] if "hw0_c" in data else None
        B = bz
        WW = self.W * self.W
        N = data["updated_pos"].shape[0] // B  # BxN, F=1, C=2

        # crop Patches;
        with global_profiler.record("feat_prepare"):
            if len(feat0_pym_list) == 3:
                feat0_pym_dino, feat0_pym_coarse, feat0_pym_fine = feat0_pym_list
                feat1_pym_dino, feat1_pym_coarse, feat1_pym_fine = feat1_pym_list

                feat0_pym_dino = rearrange(feat0_pym_dino, "B F (H W) C-> B F C H W", H=hw_d[0])
                feat1_pym_dino = rearrange(feat1_pym_dino, "B F (H W) C-> B F C H W", H=hw_d[0])
                feat0_pym_coarse = rearrange(feat0_pym_coarse, "B F (H W) C-> B F C H W", H=hw_c[0])
                feat1_pym_coarse = rearrange(feat1_pym_coarse, "B F (H W) C-> B F C H W", H=hw_c[0])
                feat0_pym_fine = rearrange(feat0_pym_fine, "B F (H W) C-> B F C H W", H=hw_f[0])
                feat1_pym_fine = rearrange(feat1_pym_fine, "B F (H W) C-> B F C H W", H=hw_f[0])

                source_fmaps_pyramid = [feat0_pym_dino, feat0_pym_coarse, feat0_pym_fine]
                target_fmaps_pyramid = [feat1_pym_dino, feat1_pym_coarse, feat1_pym_fine]

                # Project features to reduce dimensionality
                if self.fine_dims is not None:
                    with global_profiler.record("feat_project"):
                        source_fmaps_pyramid = self._project_features(source_fmaps_pyramid)
                        target_fmaps_pyramid = self._project_features(target_fmaps_pyramid)
                # target_fmaps_pyramid = self._warp_strategy(warped_feat1_pym_list, hw_d, hw_c, hw_f)

        queries_pos_feat = data["queries"]  # B N 2
        _data = {
            "occlusion_logits": data["updated_occlusion"],  # [BxN, F, 1]
            "certainty_logits": data["updated_certainty"],  # [BxN, F, 1]
        }
        _data["updated_pos"] = data["updated_pos"]  # BxN, F=1, C=2

        if not self.mem_manager.exists("updated_pos"):
            first_pos = data["queries"].reshape(-1, 1, 2)
            # Memory size: training uses smaller size for efficiency, inference uses configured size
            train_mem_size = 12
            infer_mem_size = self.causal_memory_size
            self.mem_manager.push_memory(
                "updated_pos",
                value=first_pos,
                detach=True,
                stack_dim=1,
                auto_fill=True,
                custom_size=(train_mem_size if self.training else infer_mem_size),
            )

        with global_profiler.record("source_local_crop"):
            track_feat_patch_nlvl_list = self.local_crop.get_track_feat_3lvl(
                source_fmaps_pyramid, queries_pos_feat, scales=[16, 8, 2]
            )
            track_feat_patch_nlvl_list = [
                rearrange((track_feat_patch_ilvl), "BN F C W V -> BN F (W V) C")
                for track_feat_patch_ilvl in track_feat_patch_nlvl_list
            ]

        updated_pos_nlvl, updated_occ_nlvl, updated_exp_nlvl = [], [], []
        updated_pos_nlvl_flow, updated_occ_nlvl_flow, updated_exp_nlvl_flow = [], [], []
        is_masked_list = []
        past_context_tokens = []

        for iter_idx in range(3):
            level_name = ["16x", "8x", "2x"][iter_idx]
            with global_profiler.record(f"iter_{level_name}"):
                _data["updated_pos"] = _data["updated_pos"].detach()  # BxN, F=1, C=2
                # add jitter aug if training
                if self.training and self.jitter_aug:
                    _data["updated_pos"] = self._add_jitter(_data["updated_pos"], iter_idx, hw_i[0])

                _data["occlusion_logits"] = _data["occlusion_logits"].detach()
                _data["certainty_logits"] = _data["certainty_logits"].detach()
                current_pos = _data["updated_pos"].clone()
                current_occ = _data["occlusion_logits"].clone()
                current_exp = _data["certainty_logits"].clone()

                updated_pos_fine_scale = rearrange(
                    _data["updated_pos"].clone(), "(B N) F C -> (B F) N C", B=B
                )

                # Only extract features for the current level (not all 3 levels)
                with global_profiler.record("target_local_crop"):
                    scale = [16, 8, 2][iter_idx]
                    _corr_feat_patch = self.local_crop.get_track_feat_single_level(
                        target_fmaps_pyramid[iter_idx], updated_pos_fine_scale, scale=scale
                    )
                    _corr_feat_patch_nlvl = rearrange(
                        _corr_feat_patch, "BN F C W V -> BN F (W V) C"
                    )

                _track_feat_patch_nlvl = track_feat_patch_nlvl_list[iter_idx]

                spatial_bias = None
                if self.group_prior_enable and (iter_idx in self.group_prior_apply_levels):
                    coords_curr = rearrange(current_pos[:, 0, :], "(B N) C -> B N C", B=B)
                    spatial_bias = self._build_group_prior_spatial_bias(
                        coords_init=data["queries"],
                        coords_curr=coords_curr,
                        template_patches_nlvl=track_feat_patch_nlvl_list,
                        scale=[16.0, 8.0, 2.0][iter_idx],
                        hw_i=hw_i,
                        B=B,
                        N=N,
                    )

                if iter_idx > 0:
                    _corr_feat_patch_nlvl, is_masked_this_iter = self.patch_aug(
                        _corr_feat_patch_nlvl, B, N
                    )
                else:
                    is_masked_this_iter = False
                is_masked_list.append(is_masked_this_iter)

                # ===  Prepare context tokens for the current level ===
                projected_context_tokens = []
                if iter_idx > 0:
                    for i, token in enumerate(past_context_tokens):
                        # Step 1: Add PE at the source level, where dimensions match perfectly.
                        token_with_pe = token + self.context_token_pes[i]

                        # Step 2: Now, project the combined token to the target level's dimension.
                        proj_token = token_with_pe
                        for j in range(i, iter_idx):
                            proj_token = self.context_token_projs[j](proj_token)

                        projected_context_tokens.append(proj_token)

                # Pass context tokens and get the new one back ===
                # extract last walking context from memory
                last_walking_context = self.mem_manager.get_memory(
                    key=f"walking_context_{iter_idx}", default=None
                )

                long_memory_patch_tokens = None
                if decode_all_frames and self.decode_all_frames_use_long_memory:
                    corr_key = f"causal_corr_{iter_idx}"
                    if self.mem_manager.exists(corr_key):
                        if self.training:
                            lm = self.mem_manager.get_memory(corr_key, default=None)
                            if lm is not None:
                                lm = lm.detach()
                        else:
                            # NOTE(sliding_window-eval): consider stronger test-time long-memory
                            # sampling (motion/occlusion-aware) beyond this balanced baseline.
                            lm = self.mem_manager.sample_memory(
                                key=corr_key,
                                stack_dim=1,
                                samples_length=max(1, self.decode_all_frames_long_memory_frames),
                                default=None,
                                sample_method="balanced",
                                drop_out=0,
                            )
                        if lm is not None:
                            long_memory_patch_tokens = lm

                with global_profiler.record("troma_block"):
                    res, new_context_token, next_walking_context = self.random_walk_troma_process(
                        data,
                        current_pos,
                        _track_feat_patch_nlvl,
                        _corr_feat_patch_nlvl,
                        level=iter_idx,
                        B=B,
                        N=N,
                        prior_pos_delta=None,
                        context_tokens=projected_context_tokens,
                        last_walking_context=last_walking_context,
                        spatial_bias=spatial_bias,
                        decode_all_frames=decode_all_frames,
                        long_memory_patch_tokens=long_memory_patch_tokens,
                    )
                past_context_tokens.append(new_context_token)
                # ====================================================================

                last_walking_context = self.mem_manager.set_memory(
                    key=f"walking_context_{iter_idx}", value=next_walking_context, detach=False
                )

                if res.dim() == 4:  # 4d dense head
                    _WW = res.shape[2]
                    pos_delta, occ_delta, exp_delta = (
                        res[..., _WW // 2, :2],
                        res[..., _WW // 2, 2:3],
                        res[..., _WW // 2, 3:4],
                    )
                else:
                    pos_delta, occ_delta, exp_delta = res[..., :2], res[..., 2:3], res[..., 3:4]

                pos_delta = pos_delta * [16.0, 8.0, 2.0][iter_idx]

                # if iter_idx > 0:
                #     pos_delta = occ_delta = exp_delta = 0
                updated_pos = current_pos + pos_delta
                updated_occ = current_occ + occ_delta
                updated_exp = current_exp + exp_delta

                _data["updated_pos"] = updated_pos
                _data["occlusion_logits"] = updated_occ
                _data["certainty_logits"] = updated_exp

                updated_pos_nlvl.append(updated_pos)
                updated_occ_nlvl.append(updated_occ)
                updated_exp_nlvl.append(updated_exp)

                if res.dim() == 4:  # 4d dense
                    # res: BN F WW C
                    _WW = res.shape[2]
                    pos_delta_dense, occ_delta_dense, exp_delta_dense = (
                        res[..., :, :2],
                        res[..., :, 2:3],
                        res[..., :, 3:4],
                    )

                    # Apply the same scale as sparse delta
                    scale = [16.0, 8.0, 2.0][iter_idx]
                    pos_delta_dense_scaled = pos_delta_dense * scale

                    updated_pos_dense = current_pos.detach()[..., None, :] + pos_delta_dense_scaled
                    updated_occ_dense = current_occ.detach()[..., None, :] + occ_delta_dense
                    updated_exp_dense = current_exp.detach()[..., None, :] + exp_delta_dense
                    updated_pos_nlvl_flow.append(updated_pos_dense)
                    updated_occ_nlvl_flow.append(updated_occ_dense)
                    updated_exp_nlvl_flow.append(updated_exp_dense)

        _data.update(
            {
                "updated_pos_nlvl": torch.stack(updated_pos_nlvl, dim=-2),
                "updated_occ_nlvl": torch.stack(updated_occ_nlvl, dim=-2),
                "updated_exp_nlvl": torch.stack(updated_exp_nlvl, dim=-2),
                "is_masked_list": is_masked_list,
            }
        )

        if res.dim() == 4:  # 4d dense head
            _data.update(
                {
                    "updated_pos_nlvl_flow": torch.stack(
                        updated_pos_nlvl_flow, dim=1
                    ),  # BN [F=1, stack here] WW 2
                    "updated_occ_nlvl_flow": torch.stack(updated_occ_nlvl_flow, dim=1),
                    "updated_exp_nlvl_flow": torch.stack(updated_exp_nlvl_flow, dim=1),
                }
            )

        # Compute features at final position for memory (all 3 levels needed)
        with global_profiler.record("save_state"):
            self.save_current_state(
                _data,
                B,
                N,
                WW,
                track_feat_patch_nlvl_list,
                target_fmaps_pyramid,
                corr_feat_patch_nlvl_list=None,
                store_last_only=decode_all_frames,
            )  # Will compute fresh
        return _data

    def _project_features(self, fmaps_pyramid):
        """
        Projects feature maps to a lower dimension using 1x1 convolutions.

        Args:
            fmaps_pyramid (list[torch.Tensor]): List of feature maps with shape [B, F, C, H, W].

        Returns:
            list[torch.Tensor]: Projected feature maps with target dimension.
        """
        projected_fmaps = []
        for i, fmap in enumerate(fmaps_pyramid):
            if i >= len(self.feature_projectors):
                projected_fmaps.append(fmap)
                continue

            B, F, C, H, W = fmap.shape
            # Collapse B and F dimensions for Conv2d
            fmap_reshaped = fmap.view(B * F, C, H, W)

            # Apply projection (Linear/Conv1x1)
            fmap_proj = self.feature_projectors[i](fmap_reshaped)

            # Restore dimensions
            fmap_proj = fmap_proj.view(B, F, -1, H, W)
            projected_fmaps.append(fmap_proj)

        return projected_fmaps

    def save_current_state(
        self,
        _data,
        B,
        N,
        WW,
        source_feat_patch_nlvl_list,
        target_fmaps_pyramid,
        corr_feat_patch_nlvl_list=None,
        store_last_only: bool = False,
    ):
        """
        dump current frames infos, only confident predictions are saved;

        Args:
            corr_feat_patch_nlvl_list: Pre-computed correlation features from last iteration.
                                       If provided, skip redundant feature extraction.
        """
        updated_mask = torch.sigmoid(_data["certainty_logits"]) > (0 if self.training else 0.2)

        # Memory size: training uses smaller size for efficiency, inference uses configured size
        train_mem_size = 12
        infer_mem_size = self.causal_memory_size
        mem_size = train_mem_size if self.training else infer_mem_size

        # Reuse pre-computed features if available, otherwise compute
        if corr_feat_patch_nlvl_list is None:
            updated_pos_fine_scale = rearrange(
                _data["updated_pos"].clone().detach(), "(B N) F C -> (B F) N C", B=B
            )
            corr_feat_patch_nlvl_list = self.local_crop.get_track_feat_3lvl(
                target_fmaps_pyramid, updated_pos_fine_scale, scales=[16, 8, 2]
            )
            corr_feat_patch_nlvl_list = [
                rearrange((corr_feat_patch_ilvl), "BN F C W V -> BN F (W V) C")
                for corr_feat_patch_ilvl in corr_feat_patch_nlvl_list
            ]

        updated_pos_for_mem = _data["updated_pos"]
        if store_last_only and int(updated_pos_for_mem.shape[1]) > 1:
            updated_pos_for_mem = updated_pos_for_mem[:, -1:, :]
            updated_mask = updated_mask[:, -1:, :]

        for idx, (_source_feat_patch_ilvl, corr_feat_patch_ilvl) in enumerate(
            zip(source_feat_patch_nlvl_list, corr_feat_patch_nlvl_list)
        ):
            corr_for_mem = corr_feat_patch_ilvl
            if store_last_only and int(corr_for_mem.shape[1]) > 1:
                corr_for_mem = corr_for_mem[:, -1:, ...]

            _C = corr_for_mem.shape[-1]
            _updated_mask = repeat(updated_mask, f"BN F 1 -> BN F {WW} {_C}")
            # corr_feat_patch_ilvl=self.cross_attn[idx](corr_feat_patch_ilvl, source_feat_patch_ilvl)
            self.mem_manager.push_memory(
                f"causal_corr_{idx}",
                value=corr_for_mem,
                detach=False,
                stack_dim=1,
                auto_fill=True,
                custom_size=mem_size,
                updated_mask=_updated_mask,
            )

        _updated_mask = repeat(updated_mask, "BN F 1 -> BN F 2")
        self.mem_manager.push_memory(
            key="updated_pos",
            value=updated_pos_for_mem,
            stack_dim=1,
            detach=True,
            auto_fill=True,
            custom_size=mem_size,
            updated_mask=_updated_mask,
        )
        return

    def random_walk_troma_process(
        self,
        data,
        pos_curr,
        patch_t0,
        patch_B,
        level,
        B,
        N,
        prior_pos_delta=None,
        context_tokens=None,
        last_walking_context=None,
        spatial_bias=None,
        decode_all_frames=False,
        long_memory_patch_tokens=None,
    ):
        """ """
        WW = patch_B.shape[2]

        if decode_all_frames:
            # Non-causal multi-frame decode path: keep target-frame temporal dimension
            # and let TROMA model interactions among all target frames in one pass.
            target_frames = int(patch_B.shape[1])
            if long_memory_patch_tokens is not None and int(long_memory_patch_tokens.shape[1]) > 0:
                lm = long_memory_patch_tokens
                F = int(target_frames + lm.shape[1])
                patch_random_i = repeat(patch_t0, "BN 1 WW C -> BN F WW C", F=F)
                patch_B_repeated = torch.cat([lm, patch_B], dim=1)
            else:
                F = int(target_frames)
                patch_random_i = repeat(patch_t0, "BN 1 WW C -> BN F WW C", F=F)
                patch_B_repeated = patch_B
        else:
            # Legacy causal path: use sampled memory and decode one target frame.
            F = self.causal_context_num + 1
            patch_random_mem = self.get_transpose_matrix(level, default=patch_B)
            patch_random_i = torch.cat([patch_t0, patch_random_mem], dim=1)

            if self.training and self.use_patch_erase_aug:
                patch_B = random_erase_patch(patch_B[:, 0], p=self.patch_erase_p)[:, None]
            patch_B_repeated = repeat(patch_B, f"BN 1 WW C -> BN {F} WW C")

        patch_random_i = rearrange(patch_random_i, "BN F WW C -> (BN F) WW C")
        patch_B_repeated = rearrange(patch_B_repeated, "BN F WW C -> (BN F) WW C")

        affinity_matrix_iB = self.K(patch_random_i, patch_B_repeated)

        patch_B_reshaped = rearrange(
            patch_B_repeated, "BNF (W V) C -> BNF C W V", W=int(math.sqrt(WW))
        )
        dino_pe_patch = get_pos_enc(
            patch_B_reshaped, self.new_patch_pe_lvln[level], freq=[1, 8, 8][level]
        )
        dino_pe_patch = rearrange(dino_pe_patch, "n c h w -> n (h w) c")
        gps = torch.bmm(affinity_matrix_iB, dino_pe_patch)
        tokens = torch.cat([gps, patch_random_i], dim=-1)

        tokens = rearrange(tokens, "(BN F) WW C -> BN F WW C", F=F)
        troma_block = getattr(self, f"troma_flow_{['16x', '8x', '2x'][level]}")

        # # query position
        coords_init = data["queries"]  # B, N, 2
        # # previous frame position - reshape from [BN, F, 2] to [B, N, 2]
        coords_curr = rearrange(pos_curr[:, 0, :], "(B N) C -> B N C", B=B)
        # # current iteration position - reshape from [BN, F, 2] to [B, N, 2]
        coords_prev = rearrange(data["updated_pos"][:, 0, :], "(B N) C -> B N C", B=B)
        if self.training and self.use_checkpointing:
            # Use checkpointing only during training
            # We use a lambda function because checkpoint doesn't support keyword arguments directly
            res, final_tokens_for_decoding, next_walking_context = checkpoint(
                lambda t, ci, cc, cp, ct, lt, sb: troma_block(
                    t,
                    ci,
                    cc,
                    cp,
                    context_tokens=ct,
                    last_walking_context=lt,
                    use_walking_memory=True,
                    spatial_bias=sb,
                    decode_all_frames=decode_all_frames,
                ),
                tokens,
                coords_init,
                coords_curr,
                coords_prev,
                context_tokens,
                last_walking_context,
                spatial_bias,
                # prior_pos_delta,
                use_reentrant=False,  # Recommended for modern PyTorch versions
            )
        else:
            # Use the standard forward pass during evaluation
            res, final_tokens_for_decoding, next_walking_context = troma_block(
                tokens,
                coords_init,
                coords_curr,
                coords_prev,
                context_tokens=context_tokens,
                last_walking_context=last_walking_context,
                use_walking_memory=True,
                spatial_bias=spatial_bias,
                decode_all_frames=decode_all_frames,
                decode_all_frames_target_frames=(target_frames if decode_all_frames else None),
            )

        # Clone outputs outside compiled function to avoid CUDA graph tensor overwrite
        # Required when using torch.compile with reduce-overhead mode
        if self._clone_troma_outputs:
            return res.clone(), final_tokens_for_decoding.clone(), next_walking_context.clone()
        return res, final_tokens_for_decoding, next_walking_context

    def _compute_patch_texture_score(self, patch: torch.Tensor) -> torch.Tensor:
        """Compute a simple, stable 'texture' score from a template patch.

        Args:
            patch: [BN, WW, C] patch tokens from the *template* frame (image0).

        Returns:
            score: [BN] larger => more textured / more discriminative.
        """
        # Variance across spatial positions (WW) is low on flat regions (e.g., white walls),
        # and higher on corners/edges/textures.
        return patch.var(dim=1).mean(dim=-1)

    def _build_group_prior_spatial_bias(
        self,
        *,
        coords_init: torch.Tensor,  # [B,N,2]
        coords_curr: torch.Tensor,  # [B,N,2]
        template_patches_nlvl: list[torch.Tensor],  # each [BN,1,WW,C]
        scale: float,
        hw_i: tuple[int, int],
        B: int,
        N: int,
    ) -> torch.Tensor | None:
        """Build a spatial bias over the local 7x7 patch using a robust global affine prior.

        The affine prior is estimated from a small set of textured anchor points (selected
        from the *template* patches), then converted into a Gaussian log-bias centered at
        the prior offset for each point.
        """
        if N < 3:
            return None

        anchor_level = max(0, min(int(self.group_prior_anchor_level), self.corr_num_levels - 1))
        alpha_level = max(0, min(int(self.group_prior_alpha_level), self.corr_num_levels - 1))

        # Template-based scores (stable under occlusion): use image0 patches, not current image1 patches.
        anchor_patch = template_patches_nlvl[anchor_level][:, 0]  # [BN,WW,C]
        alpha_patch = template_patches_nlvl[alpha_level][:, 0]  # [BN,WW,C]

        anchor_score = self._compute_patch_texture_score(anchor_patch).view(B, N)
        alpha_score = self._compute_patch_texture_score(alpha_patch).view(B, N)

        # Exclude clearly out-of-frame current predictions from anchor selection.
        h, w = int(hw_i[0]), int(hw_i[1])
        in_frame = (
            (coords_curr[..., 0] >= 0.0)
            & (coords_curr[..., 0] <= float(w - 1))
            & (coords_curr[..., 1] >= 0.0)
            & (coords_curr[..., 1] <= float(h - 1))
        )
        score_for_topk = anchor_score * in_frame.float()

        k = min(int(self.group_prior_anchors_topk), N)
        if k < 3:
            return None

        topk_score, topk_idx = torch.topk(score_for_topk, k=k, dim=1)
        valid_batch = topk_score.sum(dim=1) > float(self.group_prior_score_eps)

        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, 2)
        src = torch.gather(coords_init, 1, idx_exp)
        dst = torch.gather(coords_curr, 1, idx_exp)

        # Normalize weights in [0,1], keep a small epsilon for numerical stability.
        w_max = topk_score.max(dim=1, keepdim=True).values.clamp_min(1e-6)
        w0 = (topk_score / w_max).clamp_min(1e-3)

        a = fit_affine_irls(
            src,
            dst,
            w0,
            iters=int(self.group_prior_irls_iters),
            huber_delta=float(self.group_prior_huber_delta),
            reg=float(self.group_prior_reg),
        )

        pos_prior = apply_affine(a, coords_init)  # [B,N,2]

        # Convert prior to patch-grid units (feature-map pixels).
        offset = (pos_prior - coords_curr) / float(scale)  # [B,N,2]
        r = float(self.corr_radius)
        offset = offset.clamp(-r, r)

        grid = self.group_prior_local_grid.to(device=coords_init.device, dtype=coords_init.dtype)
        bias = build_spatial_bias(offset, grid, sigma=float(self.group_prior_bias_sigma))  # [B,N,WW]

        # Per-point strength: low-texture (template) points get stronger prior.
        score_min = alpha_score.min(dim=1, keepdim=True).values
        score_max = alpha_score.max(dim=1, keepdim=True).values
        denom = (score_max - score_min).clamp_min(1e-6)
        score_norm = (alpha_score - score_min) / denom
        alpha = (1.0 - score_norm).clamp(0.0, 1.0)  # [B,N]

        strength = float(self.group_prior_bias_strength) * alpha  # [B,N]
        bias = bias * strength.unsqueeze(-1)

        # Disable batches that don't have enough textured anchors.
        bias = bias * valid_batch[:, None, None].float()

        return bias.view(B * N, -1)

    def _build_troma_blocks(self, config, lvls_dim):
        """Build TROMA blocks for multi-scale refinement."""
        troma_config = config["troma_blocks"]
        patch_size = self.W**2

        # Build TROMA blocks for each level (16x, 8x, 2x)
        level_names = ["troma_16x", "troma_8x", "troma_2x"]
        for i, level_name in enumerate(level_names):
            level_cfg = troma_config[level_name]
            block_config = {
                "d_model": lvls_dim[i],
                "nhead": level_cfg["nhead"],
                "layer_num": level_cfg["layer_num"],
                "patch_size": patch_size,
                "block_type": level_cfg["block_type"],
                "shared_kv": level_cfg.get("shared_kv", True),
                "multi_frame_decoder": config.get("multi_frame_decoder", False),
                "multi_frame_decoder_mode": config.get("multi_frame_decoder_mode", "per_frame"),
                "hybrid_temporal_fusion_weight": config.get("hybrid_temporal_fusion_weight", 1.0),
            }
            setattr(
                self,
                f"troma_flow_{level_name.split('_')[1]}",
                ROMATransformerDecoder3(block_config),
            )

        # Decoder heads used to live here (flow logits, affinity prediction). They were
        # removed in favor of `ROMATransformerDecoder3.patch_head`, but the unused
        # modules were still instantiated, which wastes memory and triggers DDP unused
        # parameter detection.
        patch_pe_cfg = troma_config.get("patch_pe", {"new_pe_dim": 64})

        # Positional encoding layers
        self.new_patch_pe_lvln = nn.ModuleList(
            [
                torch.nn.Conv2d(2, patch_pe_cfg["new_pe_dim"], 1, 1)
                for i in range(self.corr_num_levels)
            ]
        )

        # Projection layers to match channel dimensions between levels
        self.context_token_projs = nn.ModuleList()
        # Learnable positional embeddings for each context token to signify its level
        self.context_token_pes = nn.ParameterList()

        for i in range(self.corr_num_levels):
            # Add a learnable positional embedding for the context token from each level i
            self.context_token_pes.append(nn.Parameter(torch.randn(1, 1, lvls_dim[i])))
            # Add a projection layer from level i to level i+1
            if i < self.corr_num_levels - 1:
                self.context_token_projs.append(nn.Linear(lvls_dim[i], lvls_dim[i + 1]))

    def _maybe_torch_compile_troma_blocks(self) -> None:
        if not self.torch_compile_enable:
            return
        if self.use_checkpointing:
            logger.warning(
                "[torch.compile] Skipping compilation because use_checkpointing=True "
                "(torch.compile + activation checkpointing is unstable)."
            )
            return
        compile_fn = getattr(torch, "compile", None)
        if compile_fn is None:
            logger.warning("[torch.compile] requested but torch.compile is unavailable")
            return

        for level in ("16x", "8x", "2x"):
            name = f"troma_flow_{level}"
            block = getattr(self, name, None)
            if block is None:
                continue
            try:
                setattr(
                    self,
                    name,
                    compile_fn(
                        block,
                        mode=self.torch_compile_mode,
                        fullgraph=self.torch_compile_fullgraph,
                    ),
                )
                logger.info(
                    "[torch.compile] Compiled %s (mode=%s, fullgraph=%s)",
                    name,
                    self.torch_compile_mode,
                    self.torch_compile_fullgraph,
                )
            except Exception as exc:
                logger.warning("[torch.compile] Failed to compile %s: %s", name, exc)

    def get_transpose_matrix(self, level, default=None):
        # Memory size: training uses smaller size for efficiency, inference uses configured size
        train_mem_size = 12
        infer_mem_size = self.causal_memory_size

        if not self.mem_manager.exists(f"causal_corr_{level}"):
            self.mem_manager.push_memory(
                f"causal_corr_{level}",
                value=default,
                detach=False,
                stack_dim=1,
                auto_fill=True,
                custom_size=(train_mem_size if self.training else infer_mem_size),
            )

        # Use 'balanced' strategy for inference: first half recent, second half distant
        # Use 'foremost' for training: consecutive frames for stability
        sample_method = "foremost" if self.training else "balanced"
        patch_random = self.mem_manager.sample_memory(
            key=f"causal_corr_{level}",
            stack_dim=1,
            samples_length=self.causal_context_num,
            default=None,
            sample_method=sample_method,
            drop_out=(0.1 if self.training else 0),
        )
        return patch_random

    def get_affinity_matrix(self, patch_A, patch_B):
        affinity_matrix = self.K(patch_A, patch_B)
        return affinity_matrix

    def _add_jitter(self, coords: torch.Tensor, level: int, image_size: int) -> torch.Tensor:
        """Add Gaussian jitter noise to coordinates for training augmentation.

        Args:
            coords: Coordinates tensor in pixel space, shape [BN, F, 2]
            level: Current refinement level (0=16x, 1=8x, 2=2x)
            image_size: Image size in pixels (height or width, assumed square)

        Returns:
            Jittered coordinates tensor
        """
        # jitter_list contains normalized jitter factors, e.g., [0.03, 0.015, 0.0075]
        # Multiply by image_size to get jitter in pixel space
        scale_factor = self.jitter_list[level] * image_size
        noise = torch.randn_like(coords) * scale_factor
        return coords + noise

    def patch_aug(self, patches_to_aug, B, N):
        """
        apply adversarial augmentation to the input feature patches;
        only activate in training mode, with a certain total probability;

        Args:
            patches_to_aug (torch.Tensor): feature patches to augment, shape [B*N, F, WW, C].
            B (int): original batch size.
            N (int): number of tracking points per sample.

        Returns:
            torch.Tensor: augmented feature patches.
            bool: a boolean value, True if augmentation is performed, False otherwise.
        """
        if not self.training or torch.rand(1) >= self.p_augment:
            return patches_to_aug, False

        rand_val = torch.rand(1)

        if rand_val < self.p_zero_mask:
            augmented_patches = torch.zeros_like(patches_to_aug)

        elif rand_val < self.p_zero_mask + self.p_replace_mask:
            augmented_patches = self.get_distractor_patch(
                patches_to_aug.shape, patches_to_aug.device
            )
        else:
            augmented_patches = self.shuffle_patches_across_points(patches_to_aug, B, N)

        return augmented_patches, True

    def get_distractor_patch(self, shape, device):
        # return random gaussian noise as a distractor patch;
        return torch.randn(shape, device=device) * 0.2

    def shuffle_patches_across_points(self, patches, B, N):
        """
        shuffle the patches across N points;
        """
        if N <= 1:
            return patches

        BN, F, WW, C = patches.shape
        patches_reshaped = patches.view(B, N, F, WW, C)

        indices = torch.stack([torch.randperm(N) for _ in range(B)]).to(patches.device)

        indices_expanded = indices.view(B, N, 1, 1, 1).expand_as(patches_reshaped)
        shuffled_patches_reshaped = torch.gather(patches_reshaped, 1, indices_expanded)

        # (B*N, F, WW, C)
        return shuffled_patches_reshaped.view_as(patches)

    # NOTE: legacy helper `_zero_init_troma_flow_decoder` removed. The associated
    # decoder heads were deleted in `_build_troma_blocks` (they were unused and
    # caused DDP unused-parameter overhead).
