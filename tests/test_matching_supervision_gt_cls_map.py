import torch
from omegaconf import OmegaConf

from retracker.training.supervision import spvs_trajs_from_matching_dataset


def test_spvs_trajs_from_matching_dataset_builds_gt_cls_map_without_conf_matrix() -> None:
    torch.manual_seed(0)

    batch_size = 2
    height = 32
    width = 32
    coarse_scale = 8
    h8, w8 = height // coarse_scale, width // coarse_scale
    last_cls = h8 * w8

    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)
    t_0to1 = torch.zeros(batch_size, 3, 4, dtype=torch.float32)
    t_0to1[:, :3, :3] = torch.eye(3, dtype=torch.float32)

    data = {
        "image0": torch.zeros(batch_size, 3, height, width, dtype=torch.float32),
        "image1": torch.zeros(batch_size, 3, height, width, dtype=torch.float32),
        "depth0": torch.ones(batch_size, height, width, dtype=torch.float32),
        "depth1": torch.ones(batch_size, height, width, dtype=torch.float32),
        "T_0to1": t_0to1,
        "K0": eye.clone(),
        "K1": eye.clone(),
        "scale0": torch.ones(batch_size, 2, dtype=torch.float32),
        "scale1": torch.ones(batch_size, 2, dtype=torch.float32),
        "pair_names": [("a", "b")] * batch_size,
    }
    config = OmegaConf.create({"fixed_coarse_spvs_num": 8})

    spvs_trajs_from_matching_dataset(data, [coarse_scale], [""], config, trajs_sample_grid=coarse_scale)

    assert "conf_matrix_gt_01" not in data
    assert "gt_cls_map" in data
    assert data["gt_cls_map"].dtype == torch.long
    assert data["gt_cls_map"].shape == (batch_size, h8 * w8)

    gt_map = data["gt_cls_map"].view(batch_size, h8, w8)

    # With identity motion + unit depth, interior coarse grid points should map to themselves.
    for b in range(batch_size):
        for y in range(1, h8):
            for x in range(1, w8):
                assert int(gt_map[b, y, x]) == y * w8 + x

    # Border points are marked invalid by the covisibility check (>0 and <W-1 / <H-1).
    assert torch.all(gt_map[:, 0, :] == last_cls)
    assert torch.all(gt_map[:, :, 0] == last_cls)

    assert "gt_cls_map_i_16x_j_8x" in data
    assert data["gt_cls_map_i_16x_j_8x"].shape == (batch_size, 1, height // 16, width // 16)

