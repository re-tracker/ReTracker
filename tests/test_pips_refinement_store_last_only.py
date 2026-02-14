import torch

from retracker.models.modules.pips_refinement import MatchesRefinement


class _MemStub:
    def __init__(self):
        self.calls = []

    def push_memory(
        self,
        key,
        value,
        stack_dim,
        detach=True,
        auto_pop=True,
        custom_size=None,
        auto_fill=False,
        updated_mask=None,
    ):
        self.calls.append(
            {
                "key": key,
                "value_shape": tuple(value.shape),
                "mask_shape": tuple(updated_mask.shape) if updated_mask is not None else None,
            }
        )


def _make_refinement_stub():
    ref = MatchesRefinement.__new__(MatchesRefinement)
    ref.training = False
    ref.causal_memory_size = 24
    ref.local_crop = None
    ref.mem_manager = _MemStub()
    return ref


def test_save_current_state_store_last_only_reduces_temporal_dim():
    ref = _make_refinement_stub()

    bn, f, ww, c = 2, 5, 49, 8
    data = {
        "updated_pos": torch.zeros((bn, f, 2)),
        "certainty_logits": torch.zeros((bn, f, 1)),
    }
    source = [torch.zeros((bn, 1, ww, c)) for _ in range(3)]
    corr = [torch.zeros((bn, f, ww, c)) for _ in range(3)]

    MatchesRefinement.save_current_state(
        ref,
        data,
        B=1,
        N=bn,
        WW=ww,
        source_feat_patch_nlvl_list=source,
        target_fmaps_pyramid=None,
        corr_feat_patch_nlvl_list=corr,
        store_last_only=True,
    )

    corr_calls = [c for c in ref.mem_manager.calls if c["key"].startswith("causal_corr_")]
    pos_calls = [c for c in ref.mem_manager.calls if c["key"] == "updated_pos"]

    assert len(corr_calls) == 3
    assert all(call["value_shape"][1] == 1 for call in corr_calls)
    assert len(pos_calls) == 1
    assert pos_calls[0]["value_shape"][1] == 1


def test_save_current_state_default_keeps_full_temporal_dim():
    ref = _make_refinement_stub()

    bn, f, ww, c = 2, 5, 49, 8
    data = {
        "updated_pos": torch.zeros((bn, f, 2)),
        "certainty_logits": torch.zeros((bn, f, 1)),
    }
    source = [torch.zeros((bn, 1, ww, c)) for _ in range(3)]
    corr = [torch.zeros((bn, f, ww, c)) for _ in range(3)]

    MatchesRefinement.save_current_state(
        ref,
        data,
        B=1,
        N=bn,
        WW=ww,
        source_feat_patch_nlvl_list=source,
        target_fmaps_pyramid=None,
        corr_feat_patch_nlvl_list=corr,
        store_last_only=False,
    )

    corr_calls = [c for c in ref.mem_manager.calls if c["key"].startswith("causal_corr_")]
    pos_calls = [c for c in ref.mem_manager.calls if c["key"] == "updated_pos"]

    assert len(corr_calls) == 3
    assert all(call["value_shape"][1] == f for call in corr_calls)
    assert len(pos_calls) == 1
    assert pos_calls[0]["value_shape"][1] == f
