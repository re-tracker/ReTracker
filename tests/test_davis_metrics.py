import numpy as np


def test_boundary_f_identical_is_one():
    from experiments.samv2_joint_eval.davis_metrics import boundary_f_measure

    m = np.zeros((20, 20), dtype=bool)
    m[5:15, 6:14] = True
    assert boundary_f_measure(m, m) == 1.0


def test_boundary_f_empty_empty_is_one():
    from experiments.samv2_joint_eval.davis_metrics import boundary_f_measure

    m = np.zeros((16, 16), dtype=bool)
    assert boundary_f_measure(m, m) == 1.0


def test_boundary_f_empty_vs_non_empty_is_zero():
    from experiments.samv2_joint_eval.davis_metrics import boundary_f_measure

    empty = np.zeros((16, 16), dtype=bool)
    non = empty.copy()
    non[3:10, 3:10] = True
    assert boundary_f_measure(empty, non) == 0.0
    assert boundary_f_measure(non, empty) == 0.0


def test_boundary_f_tolerant_to_small_shift():
    from experiments.samv2_joint_eval.davis_metrics import boundary_f_measure

    m0 = np.zeros((40, 40), dtype=bool)
    m0[10:30, 12:28] = True

    m1 = np.zeros_like(m0)
    m1[11:31, 12:28] = True  # shift down by 1px

    # Large tolerance for this tiny unit test image.
    f = boundary_f_measure(m0, m1, bound_th=0.2)
    assert f > 0.95

