"""Granger causality between two series, given any others."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from ._panel import as_series, lagged


def _fit(design: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    """Residual sum of squares of a regression with intercept."""
    design = design - design.mean(axis=0)
    target = target - target.mean()
    left = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    return float(left @ left)


def granger_causality(
    x: Any,
    y: Any,
    max_lag: int = 5,
    *,
    controls: Sequence[Any] = (),
    order: int | None = None,
) -> dict[str, float]:
    """
    Does the past of ``x`` help predict ``y`` beyond the past of ``y``?

    Parameters
    ----------
    x, y : array (n,)
        Candidate cause and effect. Both should be stationary.
    max_lag : int, default 5
        Largest number of lags considered.
    controls : sequence of arrays, optional
        Other series whose past is known as well. Without them, a driver that
        ``x`` and ``y`` share shows up as a link between the two.
    order : int, optional
        Number of lags. By default the one with the lowest BIC for the full
        model, on the same samples for every candidate.

    Returns
    -------
    dict
        ``p_value`` of the F-test on all lags of ``x`` together, ``f_stat``,
        ``order``, ``best_lag`` (the lag of ``x`` that matters most given the
        rest, a description and not a test), and ``bits``, the reduction in
        uncertainty about ``y``. For Gaussian data ``bits`` is the transfer
        entropy (Barnett, Barrett and Seth 2009).

    References
    ----------
    Granger, C. W. J. (1969). *Econometrica*, 37, 424-438.
    https://doi.org/10.2307/1912791

    Barnett, L., Barrett, A. B., & Seth, A. K. (2009). *Physical Review
    Letters*, 103, 238701. https://doi.org/10.1103/PhysRevLett.103.238701

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net.causal import granger_causality
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal(500)
    >>> y = np.r_[0, 0.6 * x[:-1]] + rng.standard_normal(500)
    >>> bool(granger_causality(x, y)["p_value"] < 0.001)
    True
    """
    x, y = as_series(x, "x"), as_series(y, "y")
    others = [as_series(z, f"controls[{i}]") for i, z in enumerate(controls)]
    n = len(y)
    if any(len(s) != n for s in [x, *others]):
        raise ValueError("series differ in length")
    top = max_lag if order is None else order
    if top < 1:
        raise ValueError("max_lag and order must be at least 1")
    n_blocks = 2 + len(others)
    if n - top <= n_blocks * top + 2:
        raise ValueError(f"{n} samples are too few for {top} lags of {n_blocks} series")

    def design(p: int, start: int) -> NDArray[np.float64]:
        lags = range(1, p + 1)
        return np.hstack([lagged(s, lags, start) for s in [x, y, *others]])

    if order is None:
        size = n - max_lag
        target = y[max_lag:]
        floor = 1e-300
        scores = [
            size * np.log(max(_fit(design(p, max_lag), target), floor) / size)
            + n_blocks * p * np.log(size)
            for p in range(1, max_lag + 1)
        ]
        order = int(np.argmin(scores)) + 1

    target = y[order:]
    full = design(order, order)
    total = float(((target - target.mean()) ** 2).sum())
    rss_full, rss_without = _fit(full, target), _fit(full[:, order:], target)
    df = len(target) - 1 - full.shape[1]
    out = {"p_value": 1.0, "f_stat": 0.0, "order": order, "best_lag": 1, "bits": 0.0}
    if rss_without <= 1e-12 * total or total == 0:
        return out  # y is constant or already predicted perfectly
    rss_full = max(rss_full, 1e-15 * total)
    f_stat = max(rss_without - rss_full, 0.0) / order / (rss_full / df)
    without_one = [_fit(np.delete(full, lag, axis=1), target) for lag in range(order)]
    out.update(
        p_value=float(stats.f.sf(f_stat, order, df)),
        f_stat=float(f_stat),
        best_lag=int(np.argmax(without_one)) + 1,
        bits=float(0.5 * np.log2(max(rss_without / rss_full, 1.0))),
    )
    return out
