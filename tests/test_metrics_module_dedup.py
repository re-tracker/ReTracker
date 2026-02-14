from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path


def _top_level_defs(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]


def test_training_metrics_has_no_duplicate_top_level_definitions() -> None:
    path = Path("retracker/training/utils/metrics.py")
    names = _top_level_defs(path)
    counts = Counter(names)
    duplicates = {name: count for name, count in counts.items() if count > 1}

    assert duplicates == {}


def test_evaluation_metrics_reuses_training_metrics_implementation() -> None:
    from retracker.evaluation import metrics as eval_metrics
    from retracker.training.utils import metrics as train_metrics

    assert eval_metrics.compute_traj_errors_video is train_metrics.compute_traj_errors_video
    assert eval_metrics.aggregate_matching_metrics is train_metrics.aggregate_matching_metrics

