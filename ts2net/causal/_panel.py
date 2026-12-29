"""Shared handling of panels, multiple testing and pairwise work."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def as_series(x: Any, name: str) -> NDArray[np.float64]:
    out = np.asarray(x, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return out


def as_panel(
    series: Any, names: Sequence[str] | None = None
) -> tuple[NDArray[np.float64], list[str]]:
    """Panel ``(n_series, n_points)`` and its names."""
    rows = [as_series(row, f"series {i}") for i, row in enumerate(series)]
    if len(rows) < 2:
        raise ValueError("at least two series are needed")
    lengths = {len(row) for row in rows}
    if len(lengths) != 1:
        raise ValueError(f"series differ in length, {sorted(lengths)}")
    labels = (
        list(names) if names is not None else [f"Series_{i}" for i in range(len(rows))]
    )
    if len(labels) != len(rows):
        raise ValueError(f"{len(labels)} series_names for {len(rows)} series")
    return np.array(rows), labels


def lagged(
    x: NDArray[np.float64], lags: Sequence[int], start: int
) -> NDArray[np.float64]:
    """Columns ``x[t - lag]`` for ``t`` from ``start`` to the end."""
    return np.column_stack([x[start - lag : len(x) - lag] for lag in lags])


def adjust_p_values(
    p: NDArray[np.float64], correction: str | None
) -> NDArray[np.float64]:
    """
    Adjust p-values for the number of tests.

    ``"fdr_bh"`` bounds the expected share of false links among those reported
    (Benjamini and Hochberg 1995), ``"holm"`` the chance of any false link.
    """
    p = np.asarray(p, dtype=np.float64)
    if correction is None or p.size == 0:
        return p.copy()
    order = np.argsort(p)
    n = len(p)
    if correction == "fdr_bh":
        scaled = p[order] * n / np.arange(1, n + 1)
        stepped = np.minimum.accumulate(scaled[::-1])[::-1]
    elif correction == "holm":
        stepped = np.maximum.accumulate(p[order] * np.arange(n, 0, -1))
    else:
        raise ValueError(
            f"correction must be 'fdr_bh', 'holm' or None, got {correction!r}"
        )
    out = np.empty(n)
    out[order] = np.minimum(stepped, 1.0)
    return out


def ordered_pairs[T](
    n_series: int, compute: Callable[[int, int], T], n_jobs: int = 1
) -> dict[tuple[int, int], T]:
    """``compute(i, j)`` for every ordered pair of different series."""
    pairs = [(i, j) for i in range(n_series) for j in range(n_series) if i != j]
    if n_jobs == 1:
        return {pair: compute(*pair) for pair in pairs}
    from joblib import Parallel, delayed

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(compute)(i, j) for i, j in pairs
    )
    return dict(zip(pairs, results, strict=True))
