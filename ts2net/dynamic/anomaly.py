"""
Network anomaly detection on rolling graph sequences.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as t_dist

#: Chance that a stationary sequence has any window flagged, by default.
FALSE_ALARM = 0.05


def _surprise(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    How far each value lies from the rest, as a standard normal deviate.

    Each value is compared with the mean and spread of the others, since one
    extreme value among few would otherwise hide in the spread it causes. The
    t statistic with ``n - 2`` degrees of freedom becomes the normal deviate of
    the same probability, so a score means the same at any length.
    """
    n = len(x)
    centered = x - np.mean(x)
    total = float(np.sum(centered**2))
    if n < 4 or total <= (1e-12 * (1 + np.abs(x).max())) ** 2 * n:
        return np.zeros(n)
    rest = np.maximum(total - centered**2 * n / (n - 1), 1e-12 * total) / (n - 2)
    t = np.abs(centered) / np.sqrt(rest * (n - 1) / n)
    return norm.isf(np.maximum(t_dist.sf(t, n - 2), 1e-300))


def anomaly_threshold(n_windows: int, n_metrics: int = 1) -> float:
    """Score that noise passes anywhere in the sequence about 5% of the time."""
    return float(norm.isf(FALSE_ALARM / (2 * max(1, n_windows * n_metrics))))


def window_anomaly_scores(
    stats: dict[str, NDArray[np.float64]],
    metrics: list[str] | None = None,
) -> NDArray[np.float64]:
    """
    Per-window anomaly score from graph summary statistics.

    The largest over the metrics of how far a window lies from all others, in
    standard deviations of a normal variable. Compare it with
    :func:`anomaly_threshold`, not with 2.

    Parameters
    ----------
    stats : dict[str, array]
        Window-level stats (e.g. from ``RollingGraphSequence.stats`` or
        ``build_windows`` output).
    metrics : list of str, optional
        Metrics to include. Defaults to numeric keys with length > 2.

    Returns
    -------
    array (n_windows,)
        Anomaly score per window (higher = more unusual).
    """
    if metrics is None:
        metrics = [
            k
            for k, v in stats.items()
            if isinstance(v, np.ndarray) and v.dtype.kind in "fi" and len(v) > 2
        ]

    if not metrics:
        n = len(next(iter(stats.values()))) if stats else 0
        return np.zeros(n, dtype=np.float64)

    z_cols = []
    for key in metrics:
        arr = np.asarray(stats[key], dtype=np.float64)
        z_cols.append(_surprise(arr))
    return np.max(np.vstack(z_cols), axis=0)


def edge_transition_anomalies(
    births: NDArray[np.float64],
    deaths: NDArray[np.float64],
    jaccard: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Anomaly scores for graph transitions (length ``n_windows - 1``).

    Combines edge births, deaths and the optional Jaccard drop, scored as in
    :func:`window_anomaly_scores`.
    """
    births = np.asarray(births, dtype=np.float64)
    deaths = np.asarray(deaths, dtype=np.float64)
    if len(births) == 0:
        return np.array([], dtype=np.float64)

    parts = [_surprise(births), _surprise(deaths)]
    if jaccard is not None:
        jaccard = np.asarray(jaccard, dtype=np.float64)
        parts.append(_surprise(1.0 - jaccard))
    return np.max(np.vstack(parts), axis=0)
