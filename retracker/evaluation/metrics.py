"""Evaluation metrics compatibility facade.

This module intentionally re-exports the canonical implementation from
``retracker.training.utils.metrics`` to avoid code duplication and drift.
"""

from retracker.training.utils.metrics import *  # noqa: F403

