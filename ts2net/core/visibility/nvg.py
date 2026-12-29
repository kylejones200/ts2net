"""
Natural Visibility Graph (NVG) implementation.

This module provides the NVG class for converting time series to graphs
using the natural visibility algorithm.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple, Union

import numpy as np
import networkx as nx
from scipy import sparse

from .convert import graph_and_matrix
from .edges import visibility_edges


class SKMixin:
    """Mixin for scikit-learn compatibility."""
    def get_params(self, deep=True):
        return {k: v for k, v in self.__dict__.items() if not k.endswith('_')}
    
    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

# Try to import numba for acceleration
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        """Dummy decorator when numba is not available."""
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


@njit(cache=True)
def _nvg_edges_numba(x: np.ndarray, weighted: bool = False, limit: int = -1, 
                     max_edges: int = -1, max_edges_per_node: int = -1,
                     t: np.ndarray | None = None):
    """
    Build NVG edges using sweepline (no dense matrix) with bounded work.
    
    Tie-Breaking Rule:
    Two points i and j are naturally visible if the line connecting (i, x[i])
    to (j, x[j]) does not intersect any intermediate points. If an intermediate
    point k lies exactly on the line (x[k] == line_height), visibility is blocked.
    Points below the line do not block visibility.
    
    Args:
        x: 1D array of time series values
        weighted: If True, weight edges by absolute difference
        limit: Maximum temporal distance (horizon limit, -1 = no limit)
        max_edges: Maximum total edges (-1 = no limit, critical scale control)
        max_edges_per_node: Maximum edges per node (-1 = no limit)
        t: Increasing sample times (None = one apart)
        
    Slopes carry the error that rounding of the input can cause. The Rust solver
    does the same, see ``Sight`` in ``graphs/visibility.rs``.

    Returns:
        rows, cols, weights, hit_limit: Edge arrays and flag if limit was hit
    """
    n = len(x)
    # Grown on demand: the worst case is n * (n - 1) / 2 and almost never met.
    alloc_size = max(16, 4 * n)
    rows = np.zeros(alloc_size, dtype=np.int64)
    cols = np.zeros(alloc_size, dtype=np.int64)
    edge_count = 0
    hit_limit = False
    times = np.arange(n).astype(np.float64) if t is None else t
    rounding = 4 * 2.220446049250313e-16
    exact = np.all(times == np.floor(times))
    
    for i in range(n):
        end = n if limit <= 0 else min(n, i + limit + 1)
        steepest = -np.inf
        taken = 0
        for j in range(i + 1, end):
            if max_edges_per_node > 0 and taken >= max_edges_per_node:
                break
            # j is visible when it stands above the line of sight set by the
            # points before it, which is the steepest slope seen so far.
            gap = times[j] - times[i]
            slope = (x[j] - x[i]) / gap
            error = rounding * (abs(x[j]) + abs(x[i])) / gap
            if not exact:
                error += rounding * abs(slope) * (abs(times[j]) + abs(times[i])) / gap
            seen = slope - error > steepest
            steepest = max(steepest, slope + error)
            if not seen:
                continue
            if max_edges > 0 and edge_count >= max_edges:
                hit_limit = True
                break
            if edge_count == alloc_size:
                alloc_size *= 2
                new_rows = np.zeros(alloc_size, dtype=np.int64)
                new_cols = np.zeros(alloc_size, dtype=np.int64)
                new_rows[:edge_count] = rows
                new_cols[:edge_count] = cols
                rows, cols = new_rows, new_cols
            rows[edge_count] = i
            cols[edge_count] = j
            edge_count += 1
            taken += 1
        if hit_limit:
            break
    
    rows = rows[:edge_count]
    cols = cols[:edge_count]
    weights = np.abs(x[rows] - x[cols]).astype(np.float64) if weighted else None
    return rows, cols, weights, hit_limit


#: Horizon applied to series longer than ``LARGE_SERIES`` when none is given.
DEFAULT_HORIZON = 5000
LARGE_SERIES = 10_000


def resolve_horizon(limit: int | None, n: int) -> int | None:
    """The horizon an NVG over ``n`` samples uses, warning when it is implied."""
    if limit is None and n > LARGE_SERIES:
        warnings.warn(
            f"NVG: n={n} is large. Applying default horizon "
            f"limit={DEFAULT_HORIZON} to prevent memory blowup. "
            "Set limit explicitly to override.",
            UserWarning,
            stacklevel=3,
        )
        return DEFAULT_HORIZON
    return limit


def warn_truncated(max_edges: int | None) -> None:
    """Say that an edge budget left the graph partial."""
    warnings.warn(
        f"NVG: Hit edge limit (max_edges={max_edges}). "
        "Graph is partial. Increase the limit for the full graph.",
        UserWarning,
        stacklevel=3,
    )


def edge_budget(max_edges: int | None, max_memory_mb: float | None) -> int | None:
    """Combine an edge cap with a memory cap, at 16 bytes per edge."""
    if max_memory_mb is None:
        return max_edges
    budget = int(max_memory_mb * 1024 * 1024 / 16)
    return budget if max_edges is None else min(max_edges, budget)


class NVG(SKMixin):
    """Natural Visibility Graph (NVG) for time series analysis.
    
    The NVG is constructed by connecting each point to all other points
    that are visible to it, where visibility is defined by a straight line
    that doesn't intersect any intermediate points.
    """
    
    def __init__(self, weighted: bool = False, sparse: bool = False, limit: Optional[int] = None,
                 max_edges: Optional[int] = None, max_edges_per_node: Optional[int] = None,
                 max_memory_mb: Optional[float] = None):
        """Initialize the NVG converter.
        
        Args:
            weighted: If True, edges will be weighted by the absolute difference
                between the connected points.
            sparse: If True, use sparse matrices for the adjacency matrix.
            limit: If provided, only connect points within temporal distance ≤ limit.
                   (R ts2net compatibility parameter, critical scale control)
            max_edges: Maximum total edges (safety cap, prevents memory blowup)
            max_edges_per_node: Maximum edges per node (additional scale control)
            max_memory_mb: Maximum memory in MB (converted to max_edges estimate)
        """
        self.weighted = weighted
        self.sparse = sparse
        self.limit = limit
        self.max_edges_per_node = max_edges_per_node
        
        self.max_edges = edge_budget(max_edges, max_memory_mb)
    
    def fit(self, x: np.ndarray) -> 'NVG':
        """Fit the NVG model to the input time series.
        
        Args:
            x: 1D array-like, shape (n_samples,)
                The input time series.
                
        Returns:
            self: Returns the instance itself.
        """
        self.x_ = np.asarray(x).squeeze()
        if self.x_.ndim != 1:
            raise ValueError("Input must be a 1D array")
        return self
    
    def transform(self) -> Tuple[nx.Graph, Union[sparse.csr_matrix, np.ndarray]]:
        """Transform the time series into an NVG.
        
        Returns:
            Tuple containing:
                - G: The natural visibility graph as a networkx Graph
                - A: The adjacency matrix as a sparse or dense array
        """
        if not hasattr(self, 'x_'):
            raise RuntimeError("Must call fit() before transform()")
            
        edges, truncated = visibility_edges(
            self.x_,
            "nvg",
            limit=resolve_horizon(self.limit, len(self.x_)),
            max_edges=self.max_edges,
            max_edges_per_node=self.max_edges_per_node,
        )
        if truncated:
            warn_truncated(self.max_edges)
        return graph_and_matrix(self.x_, edges, weighted=self.weighted)
    
    def fit_transform(self, x: np.ndarray) -> Tuple[nx.Graph, Union[sparse.csr_matrix, np.ndarray]]:
        """Fit the model to the input time series and transform it to an NVG.
        
        Args:
            x: 1D array-like, shape (n_samples,)
                The input time series.
                
        Returns:
            Tuple containing:
                - G: The natural visibility graph as a networkx Graph
                - A: The adjacency matrix as a sparse or dense array
        """
        return self.fit(x).transform()
