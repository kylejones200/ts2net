"""
One entry point for recurrence edges, whichever class or window asks for them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..exceptions import ValidationError
from .backend import resolve_compute_backend
from .embedding import embed

#: Accepted metric names. ``minkowski`` has always meant its default, p = 2.
METRICS = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "minkowski": "euclidean",
    "manhattan": "manhattan",
    "l1": "manhattan",
    "cityblock": "manhattan",
    "chebyshev": "chebyshev",
}
_SCIPY_NAMES = {"manhattan": "cityblock"}

#: Widest points the compiled k-d tree takes.
_TREE_DIMENSIONS = 16


def canonical_metric(metric: str) -> str:
    """The metric a name stands for, or ``ValueError``."""
    try:
        return METRICS[metric.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown metric: {metric}. Use one of {sorted(METRICS)}"
        ) from None


def phase_points(
    x: NDArray[np.float64], m: int | None, tau: int
) -> NDArray[np.float64]:
    """
    States of ``x``, one per row.

    A series is delay-embedded in ``m`` dimensions; ``m`` of None or 1 leaves
    each sample as its own state. An ``(n_states, d)`` array is already a set
    of states, and asking to embed it is an error.
    """
    points = np.asarray(x, dtype=np.float64)
    dimension = 1 if m is None else int(m)
    if points.ndim == 2:
        if dimension > 1:
            raise ValueError(
                f"m={m} embeds a 1-D series, but x has shape {points.shape} "
                "and already holds states"
            )
        return points
    if points.ndim != 1:
        raise ValueError(f"x must be 1-D or 2-D, got shape {points.shape}")
    if dimension == 1:
        return points[:, None]
    if len(points) - (dimension - 1) * tau < 2:
        raise ValidationError(
            f"{len(points)} samples are too few to embed with m={m}, tau={tau}"
        )
    return embed(points, dimension, tau)


def recurrence_edges(
    points: NDArray[np.float64],
    *,
    rule: str = "knn",
    k: int = 5,
    epsilon: float = 0.1,
    metric: str = "euclidean",
    backend: str = "auto",
) -> NDArray[np.int64]:
    """
    Pairs ``i < j`` of states that recur, in lexicographic order.

    Parameters
    ----------
    points : array (n_states, d)
        Finite states; see :func:`phase_points`.
    rule : {"knn", "epsilon", "radius"}
        ``knn`` joins each state to its ``k`` nearest, equal distances going to
        the earlier state. ``k`` of at least ``n_states`` joins everything.
        ``epsilon`` and its alias ``radius`` join states at most ``epsilon``
        apart.
    metric : str
        A key of ``METRICS``.
    backend : str
        ``rust`` uses a k-d tree. Anything else, and points wider than 16
        dimensions, compares every pair.

    Returns
    -------
    edges : array (m, 2)
    """
    metric = canonical_metric(metric)
    n = len(points)
    if rule == "knn":
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        k = min(int(k), n - 1)
        query: dict = {"k": k}
    elif rule in ("epsilon", "radius"):
        if not epsilon > 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        query = {"epsilon": float(epsilon)}
    else:
        raise ValueError(f"Unknown rule: {rule}. Use 'knn', 'epsilon' or 'radius'")
    if n < 2:
        return np.empty((0, 2), dtype=np.int64)

    narrow = points.shape[1] <= _TREE_DIMENSIONS
    if narrow and resolve_compute_backend(backend) == "rust":
        import ts2net_rs

        return ts2net_rs.recurrence_edges(points, metric=metric, **query)
    return _every_pair(points, metric, **query)


def _every_pair(
    points: NDArray[np.float64],
    metric: str,
    k: int | None = None,
    epsilon: float | None = None,
) -> NDArray[np.int64]:
    from scipy.spatial.distance import cdist

    n = len(points)
    found = []
    # A block of rows at a time, so memory stays O(n).
    block = max(1, 4_000_000 // n)
    for first in range(0, n, block):
        rows = np.arange(first, min(n, first + block))
        distance = cdist(points[rows], points, _SCIPY_NAMES.get(metric, metric))
        distance[np.arange(len(rows)), rows] = np.inf
        if k is not None:
            near = np.argsort(distance, axis=1, kind="stable")[:, :k]
            i, j = np.repeat(rows, k), near.ravel()
        else:
            i, j = np.nonzero(distance <= epsilon)
            i = i + first
        found.append(np.column_stack([np.minimum(i, j), np.maximum(i, j)]))
    return np.unique(np.concatenate(found), axis=0).astype(np.int64)


def density_threshold(
    points: NDArray[np.float64], target_density: float, metric: str = "euclidean"
) -> float:
    """The distance within which about ``target_density`` of all pairs lie."""
    from scipy.spatial.distance import pdist

    name = canonical_metric(metric)
    distance = pdist(points, _SCIPY_NAMES.get(name, name))
    if len(distance) == 0:
        return 0.1
    target = float(np.clip(target_density, 1e-6, 1.0)) * len(distance)
    rank = int(np.clip(target, 1, len(distance))) - 1
    return float(np.partition(distance, rank)[rank])
