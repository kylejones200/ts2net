"""Conditional independence by partial correlation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import stats


def partial_correlation(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    cond: NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    """
    Correlation of ``x`` and ``y`` with ``cond`` regressed out, and its p-value.

    The p-value is exact for independent Gaussian samples. A variable that
    ``cond`` explains completely has nothing left to correlate, and gives 0 and 1.
    """
    n = len(x)
    pair = np.column_stack([x, y])
    pair = pair - pair.mean(axis=0)
    scale = np.sqrt((pair**2).sum(axis=0))
    k = 0
    if cond is not None and cond.shape[1]:
        k = cond.shape[1]
        design = cond - cond.mean(axis=0)
        pair = pair - design @ np.linalg.lstsq(design, pair, rcond=None)[0]
    left = np.sqrt((pair**2).sum(axis=0))
    df = n - 2 - k
    if df < 1 or (left <= 1e-8 * scale).any() or (scale == 0).any():
        return 0.0, 1.0
    r = float(np.clip(pair[:, 0] @ pair[:, 1] / (left[0] * left[1]), -1, 1))
    if abs(r) == 1.0:
        return r, 0.0
    return r, float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df))


def partial_correlation_ci_test(
    data: NDArray[np.float64],
    x: int,
    y: int,
    cond: Sequence[int] = (),
    alpha: float = 0.05,
) -> tuple[bool, float, float]:
    """
    Are columns ``x`` and ``y`` of ``data`` independent given columns ``cond``?

    Returns whether independence stands at level ``alpha``, the p-value, and the
    partial correlation. It sees linear dependence only.
    """
    r, p = partial_correlation(data[:, x], data[:, y], data[:, list(cond)])
    return p > alpha, p, r
