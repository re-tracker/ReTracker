import numpy as np


def test_smooth_xyz_world_tracks_marks_and_fixes_spike():
    from retracker.apps.vipe3d.smoothing import smooth_xyz_world_tracks

    t = 9
    xyz = np.zeros((t, 1, 3), dtype=np.float32)
    xyz[:, 0, 0] = np.arange(t, dtype=np.float32) * 0.1  # x = 0.0, 0.1, ...
    xyz[:, 0, 2] = 2.0  # constant depth
    valid = np.ones((t, 1), dtype=bool)

    # Inject a large spike at frame 4.
    xyz[4, 0, 0] += 10.0

    xyz_smooth, valid_smooth, outliers = smooth_xyz_world_tracks(xyz, valid, window=5, n_sigmas=3.0)

    assert outliers.shape == (t, 1)
    assert bool(outliers[4, 0])
    assert not bool(valid_smooth[4, 0])

    # Smoothed value should be close to the underlying trend (~0.4), not the spike.
    assert abs(float(xyz_smooth[4, 0, 0]) - 0.4) < 0.5

