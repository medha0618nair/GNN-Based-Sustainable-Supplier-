"""Numerical helpers for the supplier-selection package."""
from __future__ import annotations

import random

import numpy as np
import torch


def minmax_normalise(values: np.ndarray) -> np.ndarray:
    """Return values scaled to [0, 1], handling constant inputs safely."""
    array = np.asarray(values, dtype=float)
    minimum = np.min(array)
    maximum = np.max(array)
    if np.isclose(maximum, minimum):
        return np.zeros_like(array, dtype=float)
    return (array - minimum) / (maximum - minimum)


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and Torch for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
