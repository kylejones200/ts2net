"""
Structural break detection on graph metric time series.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kstwobign, norm

#: Chance that a stationary sequence without breaks yields one, by default.
FALSE_ALARM = 0.05


def _long_run_noise(values: NDArray[np.float64]) -> float:
    """
    Long-run standard deviation of first-order autocorrelated noise around levels.

    From the variances of the differences at lags 1 and 2, which are
    ``2 v (1 - rho)`` and ``2 v (1 - rho**2)``. A change of level enters one or two
    differences only, and the largest tenth of them is left out. ``rho`` is raised by
    1.2 standard errors, since too low a value makes breaks out of drift.
    """
    spread = []
    for lag in (1, 2):
        squares = np.sort((values[lag:] - values[:-lag]) ** 2)
        kept = squares[: max(2, int(np.ceil(0.9 * len(squares))))]
        # Mean square of a normal variable below its 90% quantile of size
        spread.append(float(kept.mean()) / 0.6231)
    if spread[0] <= 0:
        return 0.0
    allowance = 1.2 / np.sqrt(len(values))
    rho = float(np.clip(spread[1] / spread[0] - 1 + allowance, 0.0, 0.95))
    return float(np.sqrt(spread[0] * (1 + rho) / 2) / (1 - rho))


def _cusum(values: NDArray[np.float64], noise: float) -> NDArray[np.float64]:
    """
    Standardized CUSUM, at index ``i`` for a new level that starts at ``i``.

    Its largest value on a sequence without a break follows the Kolmogorov
    distribution.
    """
    n = len(values)
    path = np.abs(np.cumsum(values - values.mean())[:-1])
    path = np.concatenate([[0.0], path])
    path[path <= 1e-12 * n * (1 + np.abs(values).max())] = 0.0
    if noise > 0:
        return path / (noise * np.sqrt(n))
    # No noise at all, so any change of level is real. Mark the largest.
    scores = np.zeros(n)
    if path.max() > 0:
        scores[np.argmax(path)] = np.inf
    return scores


def detect_regime_changes(
    values: NDArray[np.float64],
    method: Literal["zscore", "cusum"] = "zscore",
    threshold: float | None = None,
    min_segment: int = 3,
) -> dict[str, NDArray[np.int64] | NDArray[np.float64] | list[int]]:
    """
    Detect regime changes in a sequence of graph metrics.

    Parameters
    ----------
    values : array (n_windows,)
        Metric sampled at each graph window (e.g. average degree).
    method : {"zscore", "cusum"}, default "zscore"
        ``zscore`` finds sudden jumps, from the first differences. ``cusum`` finds
        lasting changes of level, splitting the sequence at its largest cumulative
        deviation and then each part in turn. It can find a shift smaller than the
        spread of the values, which ``zscore`` cannot.
    threshold : float, optional
        Score above which a break is reported. The default aims at a 5% chance of
        any false break in a sequence without one. It is the Kolmogorov value 1.36
        for ``cusum`` and grows with the length for ``zscore``. For ``cusum`` on 30
        to 200 values the rate was at most 5% with autocorrelation up to 0.5 and at
        most 12% at 0.9, which windows that overlap a lot can reach.
    min_segment : int, default 3
        Minimum windows between consecutive breaks.

    Returns
    -------
    dict
        ``break_indices``, the first window of each new regime, ``scores``, and
        ``segments``, zero, the breaks and the length.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if method not in ("zscore", "cusum"):
        raise ValueError(f"method must be 'zscore' or 'cusum', got {method!r}")
    if n < 3:
        return {
            "break_indices": np.array([], dtype=np.int64),
            "scores": np.zeros(n, dtype=np.float64),
            "segments": [0, n] if n else [],
        }
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")

    breaks: list[int] = []
    if method == "zscore":
        if threshold is None:
            threshold = float(norm.isf(FALSE_ALARM / (2 * (n - 1))))
        scores = np.zeros(n)
        diff = np.diff(values)
        spread = np.std(diff)
        if spread > 1e-12 * (1 + np.abs(values).max()):
            scores[1:] = np.abs(diff - diff.mean()) / spread
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] < threshold:
                break
            if all(abs(i - other) >= min_segment for other in breaks):
                breaks.append(int(i))
    else:
        if threshold is None:
            threshold = float(kstwobign.isf(FALSE_ALARM))
        noise = _long_run_noise(values)
        scores = _cusum(values, noise)
        parts = [(0, n)]
        while parts:
            start, stop = parts.pop()
            if stop - start < 2 * min_segment:
                continue
            found = _cusum(values[start:stop], noise)
            found[:min_segment] = found[stop - start - min_segment + 1 :] = 0
            at = int(np.argmax(found))
            if found[at] >= threshold:
                breaks.append(start + at)
                parts += [(start, start + at), (start + at, stop)]
    breaks.sort()
    return {
        "break_indices": np.asarray(breaks, dtype=np.int64),
        "scores": scores,
        "segments": [0, *breaks, n],
    }
