"""
Weight computation utilities for visibility graphs.

Provides functions to compute edge weights using different modes:
- absdiff: Absolute difference in values
- time_gap: Temporal distance
- slope: Slope of the line connecting points
- min_clearance: Smallest gap between the line of sight and the samples under it
"""

from __future__ import annotations

from typing import Literal
import numpy as np

WeightMode = Literal["absdiff", "time_gap", "min_clearance", "slope"]


def compute_weight(
    x: np.ndarray, i: int, j: int, mode: WeightMode, kind: str = "hvg"
) -> float:
    """Compute edge weight for visibility graph edge (i, j).
    
    Parameters
    ----------
    x : array
        Time series values
    i : int
        Source node index
    j : int
        Destination node index
    mode : str
        Weight mode: "absdiff", "time_gap", "slope", or "min_clearance"
    kind : {"hvg", "nvg"}
        Line of sight that ``"min_clearance"`` measures from: level with the
        lower end, or straight between both ends.
    
    Returns
    -------
    weight : float
        Edge weight
    """
    if i == j:
        return 0.0
    
    if mode == "absdiff":
        return float(abs(x[j] - x[i]))
    
    if mode == "time_gap":
        return float(abs(j - i))
    
    if mode == "slope":
        return float((x[j] - x[i]) / (j - i))
    
    if mode == "min_clearance":
        part = np.asarray(x)[min(i, j) : max(i, j) + 1]
        ends = np.array([[0, len(part) - 1]])
        return float(_min_clearance(part, ends, np.arange(len(part)), kind)[0])

    raise ValueError(f"Unknown weight mode: {mode}")


def _min_clearance(
    x: np.ndarray, edges: np.ndarray, t: np.ndarray, kind: str
) -> np.ndarray:
    """Gap between each line of sight and the highest sample under it.

    Infinite for neighbours, which have nothing between them.
    """
    if kind not in ("hvg", "nvg"):
        raise ValueError(f"kind must be 'hvg' or 'nvg', got {kind!r}")
    out = np.full(len(edges), np.inf)
    far = np.flatnonzero(edges[:, 1] - edges[:, 0] > 1)
    if not len(far):
        return out
    i, j = edges[far, 0], edges[far, 1]
    if kind == "hvg":
        # reduceat over (i + 1, j) pairs: the even entries are the maxima
        # of the samples strictly between the ends.
        between = np.maximum.reduceat(x, np.column_stack([i + 1, j]).ravel())[::2]
        out[far] = np.minimum(x[i], x[j]) - between
        return out
    # Every sample under every line, a bounded number of samples at a time.
    under = j - i - 1
    batch = np.cumsum(under) // 4_000_000
    for b in np.unique(batch):
        pick = np.flatnonzero(batch == b)
        first = np.cumsum(under[pick]) - under[pick]
        line = np.repeat(pick, under[pick])
        a, z = i[line], j[line]
        k = a + 1 + np.arange(len(line)) - np.repeat(first, under[pick])
        sight = x[a] + (x[z] - x[a]) * ((t[k] - t[a]) / (t[z] - t[a]))
        # Visible means positive; rounding can put it a hair below zero.
        gap = np.minimum.reduceat(sight - x[k], first)
        out[far[pick]] = np.maximum(gap, 0.0)
    return out


def recompute_weights(
    x: np.ndarray,
    edges: list,
    mode: WeightMode,
    kind: str = "hvg",
) -> list:
    """Recompute weights for existing edges using a different weight mode.
    
    Parameters
    ----------
    x : array
        Time series values
    edges : list
        List of edges as (i, j) or (i, j, old_weight) tuples
    mode : str
        Weight mode to use
    kind : {"hvg", "nvg"}
        See :func:`compute_weight`.
    
    Returns
    -------
    weighted_edges : list
        List of edges as (i, j, weight) tuples
    """
    weighted_edges = []
    for edge in edges:
        if len(edge) == 2:
            i, j = edge
        else:
            i, j = edge[0], edge[1]
        
        weight = compute_weight(x, i, j, mode, kind)
        weighted_edges.append((i, j, weight))
    
    return weighted_edges


def edge_weights(
    x: np.ndarray,
    edges: np.ndarray,
    mode: WeightMode,
    t: np.ndarray | None = None,
    kind: str = "hvg",
) -> np.ndarray:
    """Weights of every edge at once; the array form of :func:`compute_weight`.

    Parameters
    ----------
    x : array (n,)
        Time series values.
    edges : array (m, 2)
        Index pairs with ``i < j``.
    mode : str
        Weight mode.
    t : array (n,), optional
        Sample times. All but ``"absdiff"`` depend on them.
    kind : {"hvg", "nvg"}
        See :func:`compute_weight`.

    Returns
    -------
    weights : array (m,)
    """
    i, j = edges[:, 0], edges[:, 1]
    gap_in_time = j - i if t is None else t[j] - t[i]
    if mode == "absdiff":
        return np.abs(x[j] - x[i])
    if mode == "time_gap":
        return gap_in_time.astype(np.float64)
    if mode == "slope":
        return (x[j] - x[i]) / gap_in_time
    if mode == "min_clearance":
        return _min_clearance(x, edges, np.arange(len(x)) if t is None else t, kind)
    raise ValueError(f"Unknown weight mode: {mode}")
