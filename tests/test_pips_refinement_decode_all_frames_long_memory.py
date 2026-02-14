import torch
import torch.nn as nn

from retracker.models.modules.pips_refinement import MatchesRefinement


class _MemStub:
    def __init__(self):
        self.sample_calls = []
        self.get_calls = []

    def exists(self, key):
        return key.startswith("causal_corr_")

    def sample_memory(
        self,
        key,
        stack_dim,
        samples_length,
        default=None,
        sample_method="balanced",
        drop_out=0,
    ):
        self.sample_calls.append((key, samples_length, sample_method))
        return torch.zeros((2, samples_length, 49, 8))

    def get_memory(self, key, default=None):
        self.get_calls.append(key)
        if key.startswith("causal_corr_"):
            return torch.zeros((2, 2, 49, 8))
        return None

    def set_memory(self, key, value, detach=False):
        return value

    def push_memory(self, *args, **kwargs):
        return None


def test_decode_all_frames_samples_long_memory_when_enabled(monkeypatch):
    ref = MatchesRefinement.__new__(MatchesRefinement)
    nn.Module.__init__(ref)
    ref.training = False
    ref.use_checkpointing = False
    ref.decode_all_frames_use_long_memory = True
    ref.decode_all_frames_long_memory_frames = 2
    ref.group_prior_enable = False
    ref.group_prior_apply_levels = []
    ref.jitter_aug = False
    ref.use_patch_erase_aug = False
    ref.p_augment = 0
    ref.p_zero_mask = 0
    ref.p_replace_mask = 0
    ref.fine_dims = None
    ref.pips_iter_num = 3
    ref.causal_memory_size = 24
    ref.W = 7
    ref.context_token_pes = nn.ParameterList(
        [nn.Parameter(torch.zeros((1, 1, 8))) for _ in range(3)]
    )
    ref.context_token_projs = nn.ModuleList([nn.Identity(), nn.Identity()])
    ref.mem_manager = _MemStub()

    class _LocalCrop:
        @staticmethod
        def get_track_feat_3lvl(source_fmaps_pyramid, queries_pos_feat, scales):
            return [torch.zeros((2, 1, 8, 7, 7)) for _ in range(3)]

        @staticmethod
        def get_track_feat_single_level(feat, updated_pos_fine_scale, scale):
            return torch.zeros((2, 2, 8, 7, 7))

    ref.local_crop = _LocalCrop()

    calls = []

    def _rw(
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
        calls.append((level, long_memory_patch_tokens is not None))
        f = int(patch_B.shape[1])
        res = torch.zeros((2, f, 49, 4))
        ctxt = torch.zeros((2, 1, 8))
        walk = torch.zeros((2, 1, 8))
        return res, ctxt, walk

    ref.random_walk_troma_process = _rw

    def _save(*args, **kwargs):
        return None

    ref.save_current_state = _save

    data = {
        "queries": torch.zeros((1, 2, 2)),
        "hw_i": (32, 32),
        "hw0_d": (4, 4),
        "hw0_c": (4, 4),
        "hw0_f": (4, 4),
        "updated_pos": torch.zeros((2, 2, 2)),
        "updated_occlusion": torch.zeros((2, 2, 1)),
        "updated_certainty": torch.zeros((2, 2, 1)),
    }
    source = [torch.zeros((1, 1, 16, 8)) for _ in range(3)]
    target = [torch.zeros((1, 2, 16, 8)) for _ in range(3)]

    out = MatchesRefinement.forward(
        ref,
        data,
        source,
        target,
        warped_feat1_pym_list=None,
        is_get_causal_context=True,
        always_use_warped=False,
        decode_all_frames=True,
    )

    assert out["updated_pos"].shape[1] == 2
    assert len(ref.mem_manager.sample_calls) == 3
    assert all(flag for _, flag in calls)


def test_decode_all_frames_training_uses_all_window_endpoints_memory():
    ref = MatchesRefinement.__new__(MatchesRefinement)
    nn.Module.__init__(ref)
    ref.training = True
    ref.use_checkpointing = False
    ref.decode_all_frames_use_long_memory = True
    ref.decode_all_frames_long_memory_frames = 2
    ref.group_prior_enable = False
    ref.group_prior_apply_levels = []
    ref.jitter_aug = False
    ref.use_patch_erase_aug = False
    ref.p_augment = 0
    ref.p_zero_mask = 0
    ref.p_replace_mask = 0
    ref.fine_dims = None
    ref.pips_iter_num = 3
    ref.causal_memory_size = 24
    ref.W = 7
    ref.context_token_pes = nn.ParameterList(
        [nn.Parameter(torch.zeros((1, 1, 8))) for _ in range(3)]
    )
    ref.context_token_projs = nn.ModuleList([nn.Identity(), nn.Identity()])
    ref.mem_manager = _MemStub()

    class _LocalCrop:
        @staticmethod
        def get_track_feat_3lvl(source_fmaps_pyramid, queries_pos_feat, scales):
            return [torch.zeros((2, 1, 8, 7, 7)) for _ in range(3)]

        @staticmethod
        def get_track_feat_single_level(feat, updated_pos_fine_scale, scale):
            return torch.zeros((2, 2, 8, 7, 7))

    ref.local_crop = _LocalCrop()

    calls = []

    def _rw(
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
        calls.append((level, long_memory_patch_tokens is not None, long_memory_patch_tokens.shape[1]))
        f = int(patch_B.shape[1])
        res = torch.zeros((2, f, 49, 4))
        ctxt = torch.zeros((2, 1, 8))
        walk = torch.zeros((2, 1, 8))
        return res, ctxt, walk

    ref.random_walk_troma_process = _rw
    ref.save_current_state = lambda *args, **kwargs: None

    data = {
        "queries": torch.zeros((1, 2, 2)),
        "hw_i": (32, 32),
        "hw0_d": (4, 4),
        "hw0_c": (4, 4),
        "hw0_f": (4, 4),
        "updated_pos": torch.zeros((2, 2, 2)),
        "updated_occlusion": torch.zeros((2, 2, 1)),
        "updated_certainty": torch.zeros((2, 2, 1)),
    }
    source = [torch.zeros((1, 1, 16, 8)) for _ in range(3)]
    target = [torch.zeros((1, 2, 16, 8)) for _ in range(3)]

    _ = MatchesRefinement.forward(
        ref,
        data,
        source,
        target,
        warped_feat1_pym_list=None,
        is_get_causal_context=True,
        always_use_warped=False,
        decode_all_frames=True,
    )

    assert len(ref.mem_manager.sample_calls) == 0
    assert len([k for k in ref.mem_manager.get_calls if k.startswith("causal_corr_")]) == 3
    assert all(flag for _, flag, _ in calls)
    assert all(mem_f == 2 for _, _, mem_f in calls)
