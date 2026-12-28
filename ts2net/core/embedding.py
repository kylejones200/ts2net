"""
Delay embedding, the one convention every reconstruction here follows.
"""

from __future__ import annotations

import numpy as np


def embed(series: np.ndarray, dimension: int, delay: int) -> np.ndarray:
    """Delay-embed ``series``: ``E[:, i] = x[i*delay : i*delay + L]``.

    ``L = n - (dimension - 1) * delay``. One row per state, one column per
    coordinate. This is the convention used throughout the package.
    """
    series = np.asarray(series, dtype=float).ravel()
    if dimension < 1 or delay < 1:
        raise ValueError("dimension and delay must be at least 1")
    length = series.size - (dimension - 1) * delay
    if length < 2:
        raise ValueError(
            f"series of {series.size} points is too short for dimension "
            f"{dimension} at delay {delay}: it would give {length} states"
        )
    out = np.empty((length, dimension), dtype=float)
    for i in range(dimension):
        out[:, i] = series[i * delay : i * delay + length]
    return out
