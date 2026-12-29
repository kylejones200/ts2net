"""
Exact expectations and calibrated tests for visibility graphs.

A graph statistic means nothing until it is compared with what a dull process
would have given. This module supplies the comparison:

- :func:`hvg_expected_edges`: the exact mean of an HVG's edge count over every
  ordering of the values, repeated values included.
- :func:`degree_exponent`: the decay rate of the HVG degree tail.
- :func:`visibility_test`: is the graph more than the values, or more than the
  autocorrelation, would produce?
- :func:`coupling_test`: do two series share structure at the same time?

The size of each test, meaning how often it rejects when nothing is there, is
measured in ``benchmarks/science/calibration.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core.visibility.edges import horizon

#: Decay rate of the HVG degree distribution of independent continuous values.
INDEPENDENT_EXPONENT = float(np.log(1.5))


def _series(x: Any, minimum: int = 2) -> NDArray[np.float64]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"series must be 1-D, got shape {x.shape}")
    if len(x) < minimum:
        raise ValueError(f"need at least {minimum} samples, got {len(x)}")
    if not np.isfinite(x).all():
        raise ValueError("series must be finite; drop or fill missing values first")
    return x


def hvg_expected_edges(x: Any) -> float:
    """
    Mean number of HVG edges over all orderings of the values of ``x``.

    Exact for any length and any pattern of repeated values. With ``G(v)`` the
    number of samples at least ``v`` and ``G'(v)`` the number above it, the mean
    is the sum over distinct values of ``G - 1 - G' (G' - 1) / G``.

    Without repeats it is ``2n - 2 H(n)``, ``H`` the harmonic number, whose
    mean degree tends to the familiar 4. Repeats lower it: long independent
    draws of a fair coin have mean degree 2.5. An observed degree should
    therefore be read against ``2 * hvg_expected_edges(x) / len(x)``, not 4.

    Notes
    -----
    Two samples ``d`` apart are joined when the ``d - 1`` between them are all
    below the smaller. Given that the smaller is ``v``, the chance is a ratio of
    binomial coefficients, and the sum over ``d`` telescopes by the hockey-stick
    identity. The distinct-value case follows from the degree results of Luque
    et al. (2009), https://doi.org/10.1103/PhysRevE.80.046103.

    Examples
    --------
    >>> hvg_expected_edges([1, 1, 2])  # 2, 2 and 2 edges in its 3 orderings
    2.0
    """
    counts = np.unique(_series(x, 1), return_counts=True)[1]
    at_least = np.cumsum(counts[::-1])[::-1].astype(np.float64)
    above = at_least - counts
    return float(np.sum(at_least - 1 - above * (above - 1) / at_least))


def degree_exponent(x: Any, k_min: int = 4) -> float:
    """
    Decay rate ``lambda`` of the HVG degree tail, ``P(k) ~ exp(-lambda k)``.

    The maximum-likelihood estimate from nodes of degree at least ``k_min``.
    Independent continuous values give ``ln(3/2)``, about 0.405, whatever their
    distribution (Luque et al. 2009).

    Lacasa and Toral (2010) proposed that chaotic series fall below that value
    and correlated noise above it. Ravetti et al. (2014) found many exceptions,
    so treat the exponent as a description and use :func:`visibility_test` to
    decide anything.

    ``k_min`` matters. The mean degree of any long aperiodic series without
    repeated values is 4, so an estimate from all degrees would return
    ``ln(3/2)`` for every one of them.

    References
    ----------
    Lacasa, L., & Toral, R. (2010). *Physical Review E*, 82, 036120.
    https://doi.org/10.1103/PhysRevE.82.036120

    Ravetti, M. G., et al. (2014). *PLoS ONE*, 9(9), e108004.
    https://doi.org/10.1371/journal.pone.0108004
    """
    from ..core.visibility.edges import visibility_edges

    if k_min < 2:
        raise ValueError(f"k_min must be at least 2, got {k_min}")
    x = _series(x)
    edges, _ = visibility_edges(x, "hvg")
    degree = np.bincount(edges.ravel(), minlength=len(x))
    tail = degree[degree >= k_min]
    if len(tail) == 0 or tail.mean() == k_min:
        return float("inf") if len(tail) else float("nan")
    return float(np.log1p(1.0 / (tail.mean() - k_min)))


def _smooth(power: NDArray[np.float64]) -> NDArray[np.float64]:
    """Moving average over frequency, 15% of the frequency either side."""
    k = np.arange(len(power))
    half = np.maximum(2, (0.15 * k).astype(int))
    low, high = np.maximum(k - half, 0), np.minimum(k + half + 1, len(power))
    total = np.concatenate([[0.0], np.cumsum(power)])
    return (total[high] - total[low]) / (high - low)


def _latent_gaussian(x: NDArray[np.float64], seed: int = 0) -> NDArray[np.float64]:
    """
    A Gaussian series whose rank-mapped surrogates have the spectrum of ``x``.

    Mapping a surrogate onto the values of ``x`` whitens it, slightly for
    distinct values and strongly for coarsely rounded ones, so surrogates made
    from the spectrum of ``x`` itself come out rougher than ``x``. The spectrum
    is adjusted here until its surrogates, after mapping, match. Everything is
    done on normal scores, so any increasing transform of ``x`` gives the same
    answer.
    """
    from scipy.special import ndtri

    n = len(x)
    _, position, counts = np.unique(x, return_inverse=True, return_counts=True)
    level = ndtri((np.cumsum(counts) - counts / 2) / n)
    mean = counts @ level / n
    level = (level - mean) / np.sqrt(counts @ (level - mean) ** 2 / n)
    ordered = np.repeat(level, counts)

    transform = np.fft.rfft(level[position])[1:]
    target = np.abs(transform) ** 2
    wanted = _smooth(target)
    floor = 1e-9 * target.mean()
    power = target.copy()
    rng = np.random.default_rng(seed)
    draws = min(32, max(4, 32768 // n))
    ranks = np.empty((draws, n), dtype=np.int64)
    for step in range(8):
        turn = np.exp(2j * np.pi * rng.random((draws, len(power))))
        if n % 2 == 0:
            turn[:, -1] = np.sign(turn[:, -1].real)
        spectrum = np.concatenate([np.zeros((draws, 1)), np.sqrt(power) * turn], 1)
        order = np.argsort(np.fft.irfft(spectrum, n), axis=1)
        np.put_along_axis(ranks, order, np.arange(n)[None, :], axis=1)
        mapped = np.abs(np.fft.rfft(ordered[ranks], axis=1)[:, 1:]) ** 2
        got = _smooth(mapped.mean(axis=0))
        if step == 0:
            # Take off what the mapping added. Going straight there matters
            # where the added part is most of the spectrum.
            factor = np.clip(1 - (got - wanted) / np.maximum(wanted, floor), 0.02, 3)
        else:
            factor = 1 + (wanted - got) / np.maximum(_smooth(power), floor)
            factor = np.clip(factor, 0.5, 1.5)
        power *= factor
        power *= target.sum() / power.sum()
    phase = np.exp(1j * np.angle(transform))
    return np.fft.irfft(np.concatenate([[0.0], np.sqrt(power) * phase]), n)


@dataclass(frozen=True, eq=False)
class VisibilityTest:
    """
    Outcome of :func:`visibility_test`, one entry per feature.

    Attributes
    ----------
    features : tuple of str
    observed, null_mean, null_std : array
    p_value : array
        Rank among the surrogates, never below ``1 / (n_surrogates + 1)``.
    p_adjusted : array
        Corrected for having tested every feature listed.
    null : str
    n_surrogates : int
    lag1_observed, lag1_null : float
        Lag-1 autocorrelation of the series, and its mean over surrogates.
    """

    features: tuple[str, ...]
    observed: NDArray[np.float64]
    null_mean: NDArray[np.float64]
    null_std: NDArray[np.float64]
    p_value: NDArray[np.float64]
    p_adjusted: NDArray[np.float64]
    null: str
    n_surrogates: int
    lag1_observed: float
    lag1_null: float

    def __getitem__(self, feature: str) -> dict[str, float]:
        """Everything about one feature."""
        if feature not in self.features:
            raise KeyError(f"{feature!r} not in {self.features}")
        i = self.features.index(feature)
        names = ("observed", "null_mean", "null_std", "p_value", "p_adjusted")
        return {name: float(getattr(self, name)[i]) for name in names}

    def to_pandas(self):
        """One row per feature."""
        import pandas as pd

        rows = [self[name] for name in self.features]
        return pd.DataFrame(rows, index=pd.Index(self.features, name="feature"))


#: Features tested unless told otherwise.
DEFAULT_TESTED = ("degree_entropy", "irreversibility", "avg_clustering")


def _rank_p(
    observed: NDArray[np.float64], null: NDArray[np.float64], greater: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-column p-values and their single-step max-T adjustment."""
    pooled = np.vstack([observed, null])
    # Rounding must not split values that are equal in exact arithmetic.
    slack = 1e-9 * (1.0 + np.abs(observed))
    above = np.mean(pooled >= observed - slack, axis=0)
    below = np.mean(pooled <= observed + slack, axis=0)
    p = np.where(greater, above, np.minimum(1.0, 2 * np.minimum(above, below)))

    spread = pooled.std(axis=0)
    varies = spread > 1e-9 * (1.0 + np.abs(pooled.mean(axis=0)))
    score = (pooled - pooled.mean(axis=0)) / np.where(varies, spread, 1.0)
    score = np.where(greater, score, np.abs(score))
    score[:, ~varies] = -np.inf
    largest = score.max(axis=1)
    adjusted = np.mean(largest[:, None] >= score[0] - 1e-9, axis=0)
    return p, np.maximum(p, adjusted)


def visibility_test(
    x: Any,
    *,
    features: Sequence[str] = DEFAULT_TESTED,
    null: str = "linear",
    method: str = "hvg",
    limit: int | None = None,
    n_surrogates: int = 199,
    seed: int = 0,
) -> VisibilityTest:
    """
    Test visibility-graph features of a series against surrogates.

    Parameters
    ----------
    x : array (n,)
        Finite, stationary samples. Trends and level shifts break either null
        and will be reported as significant.
    features : sequence of str
        Names from :data:`ts2net.api_windows.WINDOW_FEATURES`.
        ``irreversibility`` is tested upwards, the rest in both directions.
    null : {"linear", "independent"}
        ``"linear"`` asks whether anything remains beyond autocorrelation. The
        surrogates are a Gaussian process with the autocorrelation of ``x``,
        mapped by rank onto the values of ``x``, so skewed and rounded data are
        handled. Rejecting it means nonlinearity or irreversibility.

        ``"independent"`` shuffles, and asks whether the order matters at all.
        Any autocorrelated series rejects it.
    method : {"hvg", "nvg"}
    limit : int, optional
        Longest span of an edge, in samples.
    n_surrogates : int, default 199
        The smallest p-value possible is ``1 / (n_surrogates + 1)``.
    seed : int, default 0

    Returns
    -------
    VisibilityTest

    Notes
    -----
    P-values are ranks that count the data among the surrogates (Phipson and
    Smyth 2010), and the adjustment for several features is the single-step
    max-T of Westfall and Young.

    The linear null is approximate. ``benchmarks/science/calibration.py``
    measures its false-positive rate on linear processes, rounded and skewed
    ones included. ``irreversibility`` holds its size throughout. The others can
    exceed it for short, strongly persistent or oscillating series.

    References
    ----------
    Theiler, J., et al. (1992). *Physica D*, 58, 77-94.
    https://doi.org/10.1016/0167-2789(92)90102-S

    Phipson, B., & Smyth, G. K. (2010). *Statistical Applications in Genetics
    and Molecular Biology*, 9(1), 39. https://doi.org/10.2202/1544-6115.1585

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net.stats import visibility_test
    >>> x = np.empty(1000); x[0] = 0.3
    >>> for i in range(999):
    ...     x[i + 1] = 4 * x[i] * (1 - x[i])  # chaotic, uncorrelated
    >>> bool(visibility_test(x)["irreversibility"]["p_value"] <= 0.01)
    True
    """
    import ts2net_rs

    from ..api_windows import WINDOW_FEATURES

    x = _series(x, minimum=16)
    names = tuple(features)
    unknown = [name for name in names if name not in WINDOW_FEATURES]
    if unknown or not names:
        raise ValueError(
            f"unknown features {unknown}; choose from {list(WINDOW_FEATURES)}"
        )
    if null not in ("linear", "independent"):
        raise ValueError(f"null must be 'linear' or 'independent', got {null!r}")
    if n_surrogates < 1:
        raise ValueError(f"n_surrogates must be at least 1, got {n_surrogates}")
    if x.min() == x.max():
        raise ValueError("x is constant, so every surrogate equals it")

    path_length = "avg_path_length" in names
    limit = horizon(limit)
    table, order = ts2net_rs.window_features(x, len(x), 1, method, limit, path_length)
    if null == "linear":
        source, kind, values = _latent_gaussian(x, seed), "phase", np.sort(x)
    else:
        source, kind, values = x, "shuffle", None
    surrogates, columns = ts2net_rs.surrogate_features(
        source, kind, n_surrogates, seed, values, method, limit, path_length
    )
    observed = table[0, [order.index(name) for name in names]]
    drawn = surrogates[:, [columns.index(name) for name in names]]
    greater = np.array([name == "irreversibility" for name in names])
    p, adjusted = _rank_p(observed, drawn, greater)

    centred = x - x.mean()
    lag1 = float(centred[1:] @ centred[:-1] / (centred @ centred))
    lag1_null = surrogates[:, columns.index("lag1_autocorrelation")]
    return VisibilityTest(
        features=names,
        observed=observed,
        null_mean=drawn.mean(axis=0),
        null_std=drawn.std(axis=0),
        p_value=p,
        p_adjusted=adjusted,
        null=null,
        n_surrogates=n_surrogates,
        lag1_observed=lag1,
        lag1_null=float(lag1_null.mean()),
    )


@dataclass(frozen=True, eq=False)
class CouplingTest:
    """Outcome of :func:`coupling_test`."""

    measure: str
    observed: float
    null_mean: float
    null_std: float
    p_value: float
    n_surrogates: int


def coupling_test(
    x: Any,
    y: Any,
    *,
    measure: str = "mutual_information",
    method: str = "hvg",
    n_surrogates: int = 199,
    min_shift: int | None = None,
    seed: int = 0,
    **options: Any,
) -> CouplingTest:
    """
    Test whether two series share structure at the same time.

    One series is shifted in time by random amounts, wrapping round. That keeps
    everything about each series and removes only their alignment, so
    autocorrelation cannot pass for coupling.

    Parameters
    ----------
    x, y : array (n,)
        Finite, stationary samples on a common clock. Two unrelated series with
        trends or a shared season will look coupled.
    measure : str
        ``"mutual_information"`` or ``"edge_overlap"`` of the two visibility
        graphs, or ``"joint_recurrence"``, the lift of
        :func:`ts2net.multivariate.joint_recurrence`.
    method : {"hvg", "nvg"}
        Visibility graph for the first two measures.
    n_surrogates : int, default 199
    min_shift : int, optional
        Smallest shift either way, by default ``n // 10``. Make it longer than
        the coupling delay and the correlation time.
    seed : int, default 0
    **options
        Passed to ``joint_recurrence``, which needs ``dimension`` and ``delay``.

    Notes
    -----
    Coupling at a lag beyond the reach of the graph's edges is missed. Shift one
    series first if a lag is suspected.
    """
    from ..multivariate.coupling import joint_recurrence, multichannel_visibility

    x, y = _series(x, minimum=16), _series(y, minimum=16)
    if len(x) != len(y):
        raise ValueError(f"series differ in length, {len(x)} and {len(y)}")
    if measure in ("mutual_information", "edge_overlap"):
        if options:
            raise TypeError(f"{measure} does not take {sorted(options)}")
        name = {
            "mutual_information": "interlayer_mutual_information",
            "edge_overlap": "pairwise_edge_overlap",
        }[measure]

        def statistic(other: NDArray[np.float64]) -> float:
            pair = multichannel_visibility(np.column_stack([x, other]), method=method)
            return float(getattr(pair, name)()[0, 1])

    elif measure == "joint_recurrence":

        def statistic(other: NDArray[np.float64]) -> float:
            return joint_recurrence(np.column_stack([x, other]), **options).lift

    else:
        raise ValueError(
            "measure must be 'mutual_information', 'edge_overlap' or "
            f"'joint_recurrence', got {measure!r}"
        )

    n = len(x)
    low = n // 10 if min_shift is None else int(min_shift)
    choices = np.arange(max(1, low), n - max(1, low) + 1)
    if len(choices) < n_surrogates:
        raise ValueError(
            f"only {len(choices)} shifts of at least {low} samples exist, fewer "
            f"than the {n_surrogates} surrogates asked for"
        )
    shifts = np.random.default_rng(seed).choice(choices, n_surrogates, replace=False)
    observed = statistic(y)
    null = np.array([statistic(np.roll(y, int(s))) for s in shifts])
    p, _ = _rank_p(np.array([observed]), null[:, None], np.array([True]))
    return CouplingTest(
        measure, observed, float(null.mean()), float(null.std()), float(p[0]), len(null)
    )
