import numpy as np


def test_project_unproject_pinhole_roundtrip():
    from retracker.apps.vipe3d.lift import project_pinhole, unproject_pinhole

    fx, fy, cx, cy = 100.0, 120.0, 50.0, 40.0
    xy = np.array([[60.5, 42.25]], dtype=np.float32)  # (N, 2)
    depth = np.array([2.0], dtype=np.float32)  # (N,)

    xyz = unproject_pinhole(xy, depth, fx=fx, fy=fy, cx=cx, cy=cy)
    xy_reproj = project_pinhole(xyz, fx=fx, fy=fy, cx=cx, cy=cy)

    assert np.allclose(xy_reproj, xy, atol=1e-4)


def test_lift_tracks_to_world_identity_pose():
    from retracker.apps.vipe3d.lift import InMemoryDepthSource, lift_2d_tracks_to_world

    fx, fy, cx, cy = 100.0, 100.0, 50.0, 50.0
    intrinsics = np.tile(np.array([fx, fy, cx, cy], dtype=np.float32), (3, 1))  # (T, 4)
    poses_c2w = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))  # (T, 4, 4)

    depth_map = np.full((100, 100), 2.0, dtype=np.float32)
    depth_source = InMemoryDepthSource([depth_map, depth_map, depth_map])

    tracks_xy = np.array(
        [
            [[60.0, 50.0]],
            [[61.0, 50.0]],
            [[62.0, 50.0]],
        ],
        dtype=np.float32,
    )  # (T, N=1, 2)

    xyz_world, valid = lift_2d_tracks_to_world(
        tracks_xy=tracks_xy,
        depth_source=depth_source,
        intrinsics_fx_fy_cx_cy=intrinsics,
        poses_c2w=poses_c2w,
    )

    # X = (x - cx) / fx * z, Y = (y - cy) / fy * z, Z = z
    expected = np.stack(
        [
            np.array([(60 - cx) / fx * 2.0, (50 - cy) / fy * 2.0, 2.0], dtype=np.float32),
            np.array([(61 - cx) / fx * 2.0, (50 - cy) / fy * 2.0, 2.0], dtype=np.float32),
            np.array([(62 - cx) / fx * 2.0, (50 - cy) / fy * 2.0, 2.0], dtype=np.float32),
        ],
        axis=0,
    )[:, None, :]  # (T, 1, 3)

    assert valid.shape == (3, 1)
    assert bool(valid.all())
    assert np.allclose(xyz_world, expected, atol=1e-5)


def test_static_world_gt_tracks_visibility_depth_consistency():
    from retracker.apps.vipe3d.benchmark import compute_static_world_gt_tracks
    from retracker.apps.vipe3d.lift import InMemoryDepthSource

    fx, fy, cx, cy = 100.0, 100.0, 50.0, 50.0
    intrinsics = np.tile(np.array([fx, fy, cx, cy], dtype=np.float32), (2, 1))  # (T=2, 4)
    poses_c2w = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))  # (T=2, 4, 4)

    # One static world point at Z=2m and x=y=0 in camera/world coords for identity pose.
    points_world = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)  # (N=1, 3)

    depth_map = np.full((100, 100), 2.0, dtype=np.float32)
    depth_source = InMemoryDepthSource([depth_map, depth_map])

    tracks_xy_gt, visible = compute_static_world_gt_tracks(
        points_world=points_world,
        poses_c2w=poses_c2w,
        intrinsics_fx_fy_cx_cy=intrinsics,
        depth_source=depth_source,
        depth_consistency_threshold=1e-3,
    )

    assert tracks_xy_gt.shape == (2, 1, 2)
    assert visible.shape == (2, 1)
    assert bool(visible.all())

    # Projection of (0,0,2) is (cx, cy).
    expected_xy = np.array([[[cx, cy]], [[cx, cy]]], dtype=np.float32)
    assert np.allclose(tracks_xy_gt, expected_xy, atol=1e-4)

