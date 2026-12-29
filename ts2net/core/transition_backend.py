"""
Stats-only transition network path without NetworkX materialisation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._validation import validate_series
from .backend import resolve_compute_backend
from .transition import count_transitions, ordinal_patterns
from .visibility_backend import stats_from_degree_sequences


def transition_degree_stats(
    x: NDArray[np.float64],
    *,
    symbolizer: str = "ordinal",
    order: int = 3,
    delay: int = 1,
    backend: str = "auto",
) -> dict[str, float] | None:
    """
    Graph stats for transition networks without building a NetworkX graph.

    Currently supports ``symbolizer='ordinal'`` (the streaming default).
    """
    _ = resolve_compute_backend(backend)
    x = validate_series(x, "transition_degree_stats")
    if len(x) < order + 1:
        return None

    if symbolizer.lower() != "ordinal":
        return None

    states, edges, _ = count_transitions(ordinal_patterns(x, order, delay))
    n_nodes, n_edges = len(states), len(edges)
    out_d = np.bincount(edges[:, 0], minlength=n_nodes)
    in_d = np.bincount(edges[:, 1], minlength=n_nodes)
    if n_nodes == 0:
        return {
            "n_nodes": 0,
            "n_edges": 0,
            "avg_degree": 0.0,
            "std_degree": 0.0,
        }

    return stats_from_degree_sequences(
        n_nodes=n_nodes,
        n_edges=n_edges,
        degrees=in_d + out_d,
        directed=True,
        in_degrees=in_d,
        out_degrees=out_d,
    )
