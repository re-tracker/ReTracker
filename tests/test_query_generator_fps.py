import numpy as np
import torch


def _min_pairwise_dist(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.shape[0] < 2:
        return float("inf")
    dmin = float("inf")
    for i in range(pts.shape[0]):
        for j in range(i + 1, pts.shape[0]):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            dmin = min(dmin, d)
    return dmin


def test_segmentation_fps_points_are_spread():
    from retracker.apps.config.base_config import QueryConfig
    from retracker.apps.runtime.query_generator import QueryGeneratorFactory

    video = torch.zeros((1, 1, 3, 10, 10), dtype=torch.float32)
    mask = torch.zeros((1, 1, 10, 10), dtype=torch.float32)
    mask[:, :, 1:9, 1:9] = 1.0

    qcfg = QueryConfig(strategy="segmentation_fps", initial_frame=0, use_mask_filter=True)
    gen = QueryGeneratorFactory.create(qcfg)
    queries = gen.generate(video, seg_mask=mask, num_points=4)
    assert tuple(queries.shape) == (1, 4, 3)

    pts_xy = queries[0, :, 1:3].cpu().numpy()
    assert _min_pairwise_dist(pts_xy) >= 6.0

    # All points should lie inside the mask.
    for x, y in pts_xy.tolist():
        xi, yi = int(round(x)), int(round(y))
        assert 1 <= xi <= 8
        assert 1 <= yi <= 8

