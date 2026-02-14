import torch

from retracker.models.retracker import ReTracker


class _MatchesRefinementStub:
    def __init__(self) -> None:
        self.calls: list[dict[str, torch.Tensor]] = []

    def __call__(
        self,
        fine_matches_data,
        feat0_pym_list,
        feat1_pym_list,
        warped_feat1_pym_list,
        is_get_causal_context=True,
        always_use_warped=False,
        decode_all_frames=False,
    ):
        self.calls.append(
            {
                "updated_pos": fine_matches_data["updated_pos"],
                "feat1_d": feat1_pym_list[0],
            }
        )

        updated_pos = fine_matches_data["updated_pos"] + 1.0
        updated_occ = fine_matches_data["updated_occlusion"]
        updated_exp = fine_matches_data["updated_certainty"]
        nlvl = 3

        return {
            "updated_pos": updated_pos,
            "updated_pos_nlvl": updated_pos.unsqueeze(2).repeat(1, 1, nlvl, 1),
            "updated_occ_nlvl": updated_occ.unsqueeze(2).repeat(1, 1, nlvl, 1),
            "updated_exp_nlvl": updated_exp.unsqueeze(2).repeat(1, 1, nlvl, 1),
            "occlusion_logits": updated_occ,
            "certainty_logits": updated_exp,
            "is_masked_list": [False, False, False],
        }


def _build_matcher_stub(multi_frame_decoder: bool):
    matcher = ReTracker.__new__(ReTracker)
    matcher.fixed_fine_queries_num = 1024
    matcher.multi_frame_decoder = multi_frame_decoder

    def _extract_features_sequence(images):
        b, t, *_ = images.shape
        feat = torch.zeros((b, t, 8, 2, 2), dtype=images.dtype, device=images.device)
        return {
            "feats_d": feat,
            "feats_c": feat,
            "feats_f": feat,
            "hw_d": (2, 2),
            "hw_c": (2, 2),
            "hw_f": (2, 2),
        }

    def _joint_coarse_stage(data, feats_d):
        b = int(data["images"].shape[0])
        f = int(data["images"].shape[1]) - 1
        n = int(data["queries"].shape[1])
        coarse_pos = torch.zeros((b, f, n, 2), dtype=feats_d.dtype, device=feats_d.device)
        coarse_conf = torch.zeros((b, f, n, 1), dtype=feats_d.dtype, device=feats_d.device)
        return {
            "pred_cls_queries": torch.zeros((b, f, n, 5), dtype=feats_d.dtype, device=feats_d.device),
            "pred_certainty_queries": coarse_conf,
            "pred_occlusion_queries": coarse_conf,
            "updated_pos": coarse_pos,
            "updated_occlusion": coarse_conf,
            "updated_certainty": coarse_conf,
            "mconf_logits_coarse": coarse_conf,
        }

    def _calculate_visibility(certainty_logits, occlusion_logits):
        pred_visible = torch.ones_like(certainty_logits, dtype=torch.bool)
        score = torch.ones_like(certainty_logits)
        return pred_visible, score

    matcher._extract_features_sequence = _extract_features_sequence
    matcher._joint_coarse_stage = _joint_coarse_stage
    matcher._calculate_visibility = _calculate_visibility
    matcher.matches_refinement = _MatchesRefinementStub()
    return matcher


def test_joint_forward_sequence_uses_single_multiframe_refinement_when_enabled():
    matcher = _build_matcher_stub(multi_frame_decoder=True)
    data = {
        "images": torch.zeros((1, 4, 3, 8, 8)),
        "queries": torch.tensor([[[2.0, 2.0], [4.0, 4.0]]]),
    }

    output = ReTracker.joint_forward_sequence(matcher, data, mode="train", return_dense_flow=False)

    assert len(matcher.matches_refinement.calls) == 1
    assert matcher.matches_refinement.calls[0]["feat1_d"].shape[1] == 3
    assert output["mkpts1_f"].shape == (2, 3, 2)
    assert output["pred_cls_queries"].shape == (1, 3, 2, 5)


def test_joint_forward_sequence_keeps_legacy_per_frame_refinement_by_default():
    matcher = _build_matcher_stub(multi_frame_decoder=False)
    data = {
        "images": torch.zeros((1, 4, 3, 8, 8)),
        "queries": torch.tensor([[[2.0, 2.0], [4.0, 4.0]]]),
    }

    output = ReTracker.joint_forward_sequence(matcher, data, mode="train", return_dense_flow=False)

    assert len(matcher.matches_refinement.calls) == 3
    assert all(call["feat1_d"].shape[1] == 1 for call in matcher.matches_refinement.calls)
    assert output["mkpts1_f"].shape == (2, 3, 2)
