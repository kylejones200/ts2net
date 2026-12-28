"""
Recurrence networks over point clouds, with the adjacency matrix alongside.

The search itself is :func:`ts2net.core.recurrence_edges.recurrence_edges`.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from .recurrence_edges import canonical_metric, recurrence_edges

SpatialIndex = Literal["kdtree", "ball_tree", "auto"]


def _check_index(index_type: str, metric: str) -> None:
    if index_type not in ("kdtree", "ball_tree", "auto"):
        raise ValueError(f"Unknown index_type: {index_type}")
    if index_type == "kdtree" and canonical_metric(metric) != "euclidean":
        raise ValueError(f"KD-tree only supports euclidean metric, got {metric}")


def _network(
    X: NDArray[np.float64],
    edges: NDArray[np.int64],
    metric: str,
    weighted: bool,
) -> Tuple[nx.Graph, csr_matrix]:
    n = len(X)
    rows, cols = edges[:, 0], edges[:, 1]
    if weighted:
        order = {"euclidean": 2, "manhattan": 1, "chebyshev": np.inf}
        gaps = X[rows] - X[cols]
        data = np.linalg.norm(gaps, ord=order[canonical_metric(metric)], axis=1)
    else:
        data = np.ones(len(edges))
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_weighted_edges_from(
        zip(rows.tolist(), cols.tolist(), data.tolist(), strict=True)
    )
    upper = csr_matrix((data, (rows, cols)), shape=(n, n))
    return G, upper + upper.T


def knn_recurrence_optimized(
    X: NDArray[np.float64],
    k: int,
    metric: str = "euclidean",
    index_type: SpatialIndex = "auto",
    n_jobs: Optional[int] = None,
    weighted: bool = False
) -> Tuple[nx.Graph, csr_matrix]:
    """
    Build k-NN recurrence network using spatial indexing for optimization.
    
    Equal distances go to the earlier point, so repeated points are handled.
    
    Parameters
    ----------
    X : array (n, d)
        Time series data (n points, d dimensions)
    k : int
        Number of nearest neighbors
    metric : str, default "euclidean"
        "euclidean", "manhattan" or "chebyshev"
    index_type : str, default "auto"
        Kept for compatibility. "kdtree" insists on the euclidean metric.
    n_jobs : int, optional
        Ignored. The search runs in parallel on its own;
        ``RAYON_NUM_THREADS`` bounds it.
    weighted : bool, default False
        If True, weight edges by distance
    
    Returns
    -------
    G : networkx.Graph
        k-NN recurrence network
    A : scipy.sparse.csr_matrix
        Sparse adjacency matrix
    
    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randn(1000, 10)
    >>> G, A = knn_recurrence_optimized(X, k=10, n_jobs=4)
    >>> print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    """
    X = np.asarray(X, dtype=np.float64)
    if k <= 0 or k >= len(X):
        raise ValueError(f"k must be in range [1, {len(X) - 1}], got {k}")
    _check_index(index_type, metric)
    edges = recurrence_edges(X, rule="knn", k=k, metric=metric)
    return _network(X, edges, metric, weighted)


def epsilon_recurrence_optimized(
    X: NDArray[np.float64],
    epsilon: float,
    metric: str = "euclidean",
    index_type: SpatialIndex = "auto",
    n_jobs: Optional[int] = None,
    weighted: bool = False,
    approximate: bool = True
) -> Tuple[nx.Graph, csr_matrix]:
    """
    Build epsilon recurrence network using spatial indexing for optimization.
    
    Uses spatial indexing to find all points within epsilon distance,
    avoiding the O(n²) all-pairs distance computation.
    
    Parameters
    ----------
    X : array (n, d)
        Time series data (n points, d dimensions)
    epsilon : float
        Distance threshold
    metric : str, default "euclidean"
        Distance metric
    index_type : str, default "auto"
        Kept for compatibility. "kdtree" insists on the euclidean metric.
    n_jobs : int, optional
        Ignored. The search runs in parallel on its own;
        ``RAYON_NUM_THREADS`` bounds it.
    weighted : bool, default False
        If True, weight edges by distance
    approximate : bool, default True
        Ignored. The result is always exact.
    
    Returns
    -------
    G : networkx.Graph
        Epsilon recurrence network
    A : scipy.sparse.csr_matrix
        Sparse adjacency matrix
    
    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randn(1000, 10)
    >>> G, A = epsilon_recurrence_optimized(X, epsilon=0.5, n_jobs=4)
    >>> print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    """
    X = np.asarray(X, dtype=np.float64)
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    _check_index(index_type, metric)
    edges = recurrence_edges(X, rule="epsilon", epsilon=epsilon, metric=metric)
    return _network(X, edges, metric, weighted)


def parallel_recurrence_batch(
    X_list: list[NDArray[np.float64]],
    method: str = "knn",
    k: Optional[int] = None,
    epsilon: Optional[float] = None,
    n_jobs: Optional[int] = None,
    **kwargs
) -> list[Tuple[nx.Graph, csr_matrix]]:
    """
    Build recurrence networks for multiple time series in turn, each in parallel.
    
    Parameters
    ----------
    X_list : list of arrays
        List of time series (each can have different length)
    method : str, default "knn"
        Method: "knn" or "epsilon"
    k : int, optional
        Number of neighbors (for knn method)
    epsilon : float, optional
        Distance threshold (for epsilon method)
    n_jobs : int, optional
        Ignored. The search runs in parallel on its own;
        ``RAYON_NUM_THREADS`` bounds it.
    **kwargs
        Additional arguments passed to recurrence functions
    
    Returns
    -------
    results : list of (Graph, csr_matrix) tuples
        List of recurrence networks
    
    Examples
    --------
    >>> import numpy as np
    >>> X_list = [np.random.randn(100, 5) for _ in range(10)]
    >>> results = parallel_recurrence_batch(X_list, method="knn", k=10, n_jobs=4)
    >>> print(f"Processed {len(results)} networks")
    """
    if method == "knn":
        if k is None:
            raise ValueError("k required for knn method")
        return [knn_recurrence_optimized(X, k=k, **kwargs) for X in X_list]
    if epsilon is None:
        raise ValueError("epsilon required for epsilon method")
    return [epsilon_recurrence_optimized(X, epsilon=epsilon, **kwargs) for X in X_list]
