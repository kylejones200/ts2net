"""Transfer entropy, a measure of directed dependence that is not limited to linear."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.special import digamma, ndtri

from ._panel import as_series, lagged
from .granger import _fit


def _scores(x: NDArray[np.float64], rng: np.random.Generator) -> NDArray[np.float64]:
    """Normal scores, equal values ranked at random."""
    order = np.lexsort((rng.random(len(x)), x))
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    return ndtri((ranks + 0.5) / len(x))


def _knn_information(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    k: int,
) -> float:
    """``I(x; y | z)`` in bits, by nearest neighbours (Frenzel and Pompe 2007)."""
    joint = np.hstack([x, y, z])
    reach = cKDTree(joint).query(joint, k + 1, p=np.inf)[0][:, -1]
    reach = np.nextafter(reach, 0)  # neighbours strictly nearer than the k-th

    def count(space: NDArray[np.float64]) -> NDArray[np.float64]:
        found = cKDTree(space).query_ball_point(
            space, reach, p=np.inf, return_length=True
        )
        return digamma(np.maximum(found, 1))

    nats = digamma(k) + np.mean(
        count(z) - count(np.hstack([x, z])) - count(np.hstack([y, z]))
    )
    return float(nats / np.log(2))


def _discrete_information(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> float:
    """``I(x; y | z)`` in bits from the frequencies of whole numbers."""

    def entropy(*parts: NDArray[np.float64]) -> float:
        counts = np.unique(np.hstack(parts), axis=0, return_counts=True)[1]
        p = counts / counts.sum()
        return float(-(p * np.log2(p)).sum())

    return entropy(x, z) + entropy(y, z) - entropy(x, y, z) - entropy(z)


def _bins(x: NDArray[np.float64], bins: int) -> NDArray[np.float64]:
    """Up to ``bins`` classes of about equal count. Equal values share a class."""
    values, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(values) <= bins:
        return index.astype(np.float64)
    middle = (np.cumsum(counts) - counts / 2) / len(x)
    return np.floor(middle * bins)[index]


def _history(y: NDArray[np.float64], largest: int = 3) -> int:
    """Autoregressive order of ``y`` by BIC, from 1 to ``largest``."""
    n = len(y) - largest
    target = y[largest:]
    scores = [
        n * np.log(max(_fit(lagged(y, range(1, p + 1), largest), target), 1e-300) / n)
        + p * np.log(n)
        for p in range(1, largest + 1)
    ]
    return int(np.argmin(scores)) + 1


class _Problem:
    """Aligned samples of present, candidate causes and conditions."""

    def __init__(
        self,
        x: Any,
        y: Any,
        lags: Sequence[int],
        history: int | None,
        controls: Sequence[Any],
        method: str,
        bins: int,
        k: int | None,
        seed: int,
    ) -> None:
        x, y = as_series(x, "x"), as_series(y, "y")
        others = [as_series(z, f"controls[{i}]") for i, z in enumerate(controls)]
        if any(len(s) != len(y) for s in [x, *others]):
            raise ValueError("series differ in length")
        if not len(lags) or min(lags) < 1:
            raise ValueError("lags must be at least 1")
        rng = np.random.default_rng(seed)
        if method == "knn":
            x, y = _scores(x, rng), _scores(y, rng)
            others = [_scores(z, rng) for z in others]
        elif method == "discrete":
            if bins < 2:
                raise ValueError(f"bins must be at least 2, got {bins}")
            x, y = _bins(x, bins), _bins(y, bins)
            others = [_bins(z, bins) for z in others]
        else:
            raise ValueError(f"method must be 'knn' or 'discrete', got {method!r}")
        if len(y) < 20:
            raise ValueError(f"{len(y)} samples are too few")
        self.history = _history(y) if history is None else history
        if self.history < 1:
            raise ValueError("history must be at least 1")
        start = max(*lags, self.history, 1)
        if len(y) - start < 20:
            raise ValueError(f"{len(y)} samples are too few for lag {max(lags)}")
        past = range(1, self.history + 1)
        reach = sorted({*past, *lags}) if others else []
        self.now = y[start:, None]
        self.cause = lagged(x, lags, start)
        self.given = np.hstack(
            [lagged(y, past, start), *(lagged(z, reach, start) for z in others)]
        )
        self.method = method
        n = len(self.now)
        self.k = min(max(5, n // 50) if k is None else k, n - 2)
        self.rng = rng

    def information(self, cause: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transfer entropy for each lag, one per column of ``cause``."""
        columns = [cause[:, [j]] for j in range(cause.shape[1])]
        if self.method == "discrete":
            return np.array(
                [_discrete_information(c, self.now, self.given) for c in columns]
            )
        return np.array(
            [_knn_information(c, self.now, self.given, self.k) for c in columns]
        )

    def neighbours(self, count: int) -> NDArray[np.int64]:
        """Samples with nearly the same conditions, for each sample."""
        # Random tie-breaking. Discrete conditions repeat exactly.
        near = self.given + 1e-6 * self.rng.random(self.given.shape)
        return cKDTree(near).query(near, count, p=np.inf)[1]

    def local_shuffle(self, near: NDArray[np.int64]) -> NDArray[np.int64]:
        """Swap samples whose conditions agree, each used once where possible."""
        n, count = near.shape
        shuffled = np.take_along_axis(
            near, np.argsort(self.rng.random((n, count)), axis=1), axis=1
        ).tolist()
        used = [False] * n
        chosen = np.empty(n, dtype=np.int64)
        for i in self.rng.permutation(n).tolist():
            pick = shuffled[i][-1]
            for candidate in shuffled[i]:
                if not used[candidate]:
                    pick = candidate
                    break
            used[pick] = True
            chosen[i] = pick
        return chosen


def transfer_entropy(
    x: Any,
    y: Any,
    lag: int = 1,
    *,
    history: int | None = None,
    controls: Sequence[Any] = (),
    method: Literal["knn", "discrete"] = "knn",
    k: int | None = None,
    bins: int = 3,
    seed: int = 0,
) -> float:
    """
    Transfer entropy from ``x`` to ``y``, in bits.

    This is the information ``x[t - lag]`` holds about ``y[t]`` beyond what the
    past of ``y`` holds, ``I(y[t]; x[t - lag] | y[t - 1], ..., y[t - history])``.

    Parameters
    ----------
    x, y : array (n,)
        Source and target.
    lag : int, default 1
    history : int, optional
        Samples of the past of ``y`` to condition on. Chosen between 1 and 3 by
        BIC when omitted.
    controls : sequence of arrays, optional
        Series whose past is conditioned on as well. Every one adds dimensions,
        so a few hundred samples support one or two at most.
    method : {"knn", "discrete"}
        ``"knn"`` for continuous data. ``"discrete"`` for data with few distinct
        values, or grouped into ``bins`` classes of equal count.
    k : int, optional
        Neighbours for ``"knn"``. By default 2% of the samples, at least 5.
    bins : int, default 3
        Classes per variable for ``"discrete"``. The estimate is biased upwards
        by about ``(bins - 1)**2 * bins**history / (1.39 * n)`` bits.
    seed : int, default 0
        Breaks ties between equal values.

    Returns
    -------
    float
        The estimate. The ``"knn"`` estimate scatters around zero for unrelated
        series and can be slightly negative.

    Notes
    -----
    The size of an estimate does not show that it is real. Use
    :func:`transfer_entropy_test`.

    References
    ----------
    Schreiber, T. (2000). *Physical Review Letters*, 85, 461.
    https://doi.org/10.1103/PhysRevLett.85.461

    Frenzel, S., & Pompe, B. (2007). *Physical Review Letters*, 99, 204101.
    https://doi.org/10.1103/PhysRevLett.99.204101
    """
    problem = _Problem(x, y, [lag], history, controls, method, bins, k, seed)
    return float(problem.information(problem.cause)[0])


def transfer_entropy_test(
    x: Any,
    y: Any,
    lags: int | Sequence[int] = 1,
    *,
    history: int | None = None,
    controls: Sequence[Any] = (),
    method: Literal["knn", "discrete"] = "knn",
    k: int | None = None,
    bins: int = 3,
    n_permutations: int = 199,
    seed: int = 0,
) -> dict[str, float]:
    """
    Is the transfer entropy from ``x`` to ``y`` more than chance?

    Past values of ``x`` are exchanged between moments at which the conditions,
    the past of ``y`` and of ``controls``, were nearly the same. That keeps how
    ``x`` depends on the conditions and removes only what it adds (Runge 2018). Parameters not listed
    here are those of :func:`transfer_entropy`.

    Parameters
    ----------
    lags : int or sequence of int
        With several lags the largest transfer entropy is tested against the
        largest of every permutation, so looking at more lags costs power and
        not validity.
    n_permutations : int, default 199
        The smallest p-value possible is ``1 / (n_permutations + 1)``.

    Returns
    -------
    dict
        ``te`` in bits at ``best_lag``, ``p_value``, ``null_mean``, ``history``.

    References
    ----------
    Runge, J. (2018). *Proc. AISTATS*, PMLR 84, 938-947.
    https://proceedings.mlr.press/v84/runge18a.html
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")
    wanted = [int(lags)] if np.ndim(lags) == 0 else [int(v) for v in lags]  # type: ignore[arg-type,union-attr]
    problem = _Problem(x, y, wanted, history, controls, method, bins, k, seed)
    observed = problem.information(problem.cause)
    best = int(np.argmax(observed))
    near = problem.neighbours(5)
    null = np.array(
        [
            problem.information(problem.cause[problem.local_shuffle(near)]).max()
            for _ in range(n_permutations)
        ]
    )
    reached = np.count_nonzero(null >= observed[best] - 1e-12)
    return {
        "te": float(observed[best]),
        "p_value": float((1 + reached) / (n_permutations + 1)),
        "best_lag": wanted[best],
        "null_mean": float(null.mean()),
        "history": problem.history,
    }
