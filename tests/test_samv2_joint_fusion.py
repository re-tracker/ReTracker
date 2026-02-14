import numpy as np


def test_compute_point_support_ratio():
    from retracker.apps.runtime.samv2_joint_fusion import compute_point_support

    m = np.zeros((5, 5), dtype=bool)
    m[2, 2] = True
    m[2, 3] = True

    pts = np.array(
        [
            [2, 2],  # in
            [3, 2],  # in
            [0, 0],  # out
            [10, 10],  # out of bounds
        ],
        dtype=np.float32,
    )
    support = compute_point_support(m, pts)
    assert support == 0.5


def test_select_cc_by_point_support():
    from retracker.apps.runtime.samv2_joint_fusion import select_cc_by_point_support

    m = np.zeros((10, 10), dtype=bool)
    m[1:4, 1:4] = True  # cc0
    m[6:9, 6:9] = True  # cc1

    pts = np.array([[2, 2], [2, 3], [7, 7]], dtype=np.float32)  # mostly cc0
    out = select_cc_by_point_support(m, pts)

    assert out[2, 2] and out[2, 3]
    assert not out[7, 7]


def test_estimate_affine_inliers_translation():
    from retracker.apps.runtime.samv2_joint_fusion import estimate_affine_inliers

    prev = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5]], dtype=np.float32)
    dx, dy = 2.0, 3.0
    curr = prev + np.array([dx, dy], dtype=np.float32)[None]

    A, inliers = estimate_affine_inliers(prev, curr, ransac_thresh_px=0.1)
    assert A is not None
    assert inliers.dtype == bool
    assert int(inliers.sum()) >= 4
    assert abs(float(A[0, 2]) - dx) < 0.25
    assert abs(float(A[1, 2]) - dy) < 0.25


def test_point_distance_gate_radius_1():
    from retracker.apps.runtime.samv2_joint_fusion import point_distance_gate

    gate = point_distance_gate((5, 5), np.array([[2.0, 2.0]], dtype=np.float32), thr_px=1.0)
    assert gate.shape == (5, 5)

    # Center + 4-neighbors.
    assert gate[2, 2]
    assert gate[2, 1]
    assert gate[2, 3]
    assert gate[1, 2]
    assert gate[3, 2]

    # Diagonals should be farther than 1px.
    assert not gate[1, 1]
    assert not gate[1, 3]
    assert not gate[3, 1]
    assert not gate[3, 3]
