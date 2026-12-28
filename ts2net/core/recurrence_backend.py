"""
Backend-routed recurrence network stats (degree-only, no edge materialisation).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._validation import validate_series
from .backend import resolve_compute_backend
from .recurrence_edges import phase_points, recurrence_edges
from .visibility_backend import stats_from_degree_sequences


def recurrence_degree_stats(
    x: NDArray[np.float64],
    *,
    rule: str = "knn",
    k: int = 5,
    epsilon: float = 0.1,
    m: int | None = None,
    tau: int = 1,
    metric: str = "euclidean",
    backend: str = "auto",
) -> dict[str, float] | None:
    """
    Degree-only graph stats for recurrence networks.

    Parameters are those of :class:`ts2net.RecurrenceNetwork`. Returns ``None``
    when the Rust path does not apply.
    """
    if resolve_compute_backend(backend) != "rust":
        return None
    x = validate_series(x, "recurrence_degree_stats")
    points = phase_points(x, m, tau)
    edges = recurrence_edges(
        points, rule=rule or "knn", k=k, epsilon=epsilon, metric=metric
    )
    return stats_from_degree_sequences(
        n_nodes=len(points),
        n_edges=len(edges),
        degrees=np.bincount(edges.ravel(), minlength=len(points)),
    )
