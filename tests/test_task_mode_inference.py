import torch


def test_infer_task_mode_matching_pair_images():
    from retracker.training.lightning_module import PL_ReTracker

    batch = {"task_type": ["matching"], "images": torch.zeros((2, 2, 3, 16, 16))}
    assert PL_ReTracker._infer_task_mode_from_batch(batch) == "matching"


def test_infer_task_mode_matching_multiframe_routes_to_tracking():
    from retracker.training.lightning_module import PL_ReTracker

    batch = {"task_type": ["matching"], "images": torch.zeros((1, 12, 3, 16, 16))}
    assert PL_ReTracker._infer_task_mode_from_batch(batch) == "tracking"


def test_infer_task_mode_no_task_type_uses_frame_heuristic():
    from retracker.training.lightning_module import PL_ReTracker

    batch = {"images": torch.zeros((1, 2, 3, 16, 16))}
    assert PL_ReTracker._infer_task_mode_from_batch(batch) == "matching"

    batch = {"images": torch.zeros((1, 4, 3, 16, 16))}
    assert PL_ReTracker._infer_task_mode_from_batch(batch) == "tracking"
