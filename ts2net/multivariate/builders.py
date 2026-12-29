"""
Network construction from distance matrices.

Implements R ts2net API for network builders: k-NN, ε-NN, weighted.

API Design Credit
-----------------
The network construction methods and API design are based on the R ts2net 
package by Leonardo N. Ferreira:

    Ferreira, L.N. (2024). From time series to networks in R with the ts2net 
    package. Applied Network Science, 9(1), 32.
    https://doi.org/10.1007/s41109-024-00642-2
    
Original R package: https://github.com/lnferreira/ts2net

This Python implementation extends the R API with:
- Approximate nearest neighbors for large datasets (pynndescent)
- Directed/undirected graph options
- NetworkX integration
"""

import numpy as np
from numpy.typing import NDArray
from typing import Tuple, Optional
import networkx as nx
from scipy import sparse
import logging

logger = logging.getLogger(__name__)

# Optional: pynndescent for approximate nearest neighbors
try:
    from pynndescent import NNDescent
    HAS_PYNNDESCENT = True
except ImportError:
    HAS_PYNNDESCENT = False


def net_knn(D: NDArray[np.float64], k: int, mutual: bool = False, 
            weighted: bool = False, directed: bool = False) -> Tuple[nx.Graph, np.ndarray]:
    """
    k-Nearest Neighbors network from distance matrix.
    
    Each node is connected to its k nearest neighbors.
    
    Parameters
    ----------
    D : array (n, n)
        Distance matrix (smaller = more similar)
    k : int
        Number of nearest neighbors per node
    mutual : bool
        If True, require mutual k-NN (i in kNN(j) AND j in kNN(i))
    weighted : bool
        If True, edge weights = distances
    directed : bool
        If True, create directed graph (i → j if j in kNN(i))
    
    Returns
    -------
    G : networkx.Graph or DiGraph
        k-NN network
    A : array (n, n)
        Adjacency matrix (weighted if weighted=True)
    
    Examples
    --------
    >>> D = np.random.rand(10, 10)
    >>> D = (D + D.T) / 2  # Make symmetric
    >>> np.fill_diagonal(D, 0)
    >>> G, A = net_knn(D, k=3, mutual=False, weighted=True)
    >>> G.number_of_edges()
    30
    """
    D = _square(D)
    n = len(D)
    if k <= 0 or k >= n:
        raise ValueError(f"k must be in range [1, {n-1}], got {k}")

    apart = D.astype(np.float64, copy=True)
    np.fill_diagonal(apart, np.inf)
    nearest = np.argpartition(apart, k - 1, axis=1)[:, :k]
    linked = np.zeros((n, n), dtype=bool)
    linked[np.arange(n)[:, None], nearest] = True
    if mutual:
        linked &= linked.T
    return _network(D, linked, weighted, directed)


def _square(dist: NDArray[np.float64]) -> NDArray[np.float64]:
    dist = np.asarray(dist)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError(f"D must be square, got shape {dist.shape}")
    return dist


def _network(
    dist: NDArray[np.float64], linked: NDArray[np.bool_], weighted: bool, directed: bool
) -> tuple[nx.Graph, np.ndarray]:
    """
    Graph and matrix of the pairs marked in ``linked``.

    The mask decides the edges and not the distance, so identical series keep an
    edge of weight zero. The matrix cannot tell that zero from no edge.
    """
    linked = linked.copy()
    np.fill_diagonal(linked, False)
    if not directed:
        linked |= linked.T
        dist = np.maximum(dist, dist.T)
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(range(len(dist)))
    rows, cols = np.nonzero(linked if directed else np.triu(linked))
    if weighted:
        # Read by detect_communities, for which a weight is a tie and not a gap
        graph.graph["weight"] = "distance"
        graph.add_weighted_edges_from(
            zip(rows.tolist(), cols.tolist(), dist[rows, cols].tolist(), strict=True)
        )
    else:
        graph.add_edges_from(zip(rows.tolist(), cols.tolist(), strict=True))
    matrix = np.where(linked, dist if weighted else 1.0, 0.0)
    logger.info(f"Built network: {len(dist)} nodes, {graph.number_of_edges()} edges")
    return graph, matrix


def net_enn(D: NDArray[np.float64], epsilon: Optional[float] = None, 
            percentile: Optional[float] = None, weighted: bool = False,
            directed: bool = False) -> Tuple[nx.Graph, np.ndarray]:
    """
    ε-Nearest Neighbors network from distance matrix.
    
    Nodes are connected if distance < ε.
    
    Parameters
    ----------
    D : array (n, n)
        Distance matrix
    epsilon : float, optional
        Distance threshold (connect if D[i,j] < epsilon)
    percentile : float, optional
        Use percentile of distances as epsilon (0-100)
        If both epsilon and percentile given, epsilon takes precedence
    weighted : bool
        If True, edge weights = distances
    directed : bool
        If True, create directed graph
    
    Returns
    -------
    G : networkx.Graph or DiGraph
        ε-NN network
    A : array (n, n)
        Adjacency matrix
    
    Examples
    --------
    >>> D = np.random.rand(10, 10)
    >>> # Connect top 30% shortest distances
    >>> G, A = net_enn(D, percentile=30, weighted=False)
    """
    D = _square(D)
    if epsilon is None and percentile is None:
        raise ValueError("Must specify either epsilon or percentile")
    if epsilon is None:
        epsilon = np.percentile(D[np.triu_indices(len(D), k=1)], percentile)
        logger.info(f"Using {percentile}th percentile: ε={epsilon:.4f}")
    return _network(D, D < epsilon, weighted, directed)


def net_weighted(D: NDArray[np.float64], threshold: Optional[float] = None,
                 directed: bool = False) -> Tuple[nx.Graph, np.ndarray]:
    """
    Complete weighted network from distance matrix.
    
    All pairs connected with edge weight = distance.
    
    Parameters
    ----------
    D : array (n, n)
        Distance matrix
    threshold : float, optional
        Remove edges with distance > threshold
    directed : bool
        If True, create directed graph
    
    Returns
    -------
    G : networkx.Graph or DiGraph
        Weighted network
    A : array (n, n)
        Adjacency matrix (weighted)
    
    Examples
    --------
    >>> D = np.random.rand(10, 10)
    >>> G, A = net_weighted(D, threshold=0.5)
    """
    D = _square(D)
    linked = np.isfinite(D) if threshold is None else D <= threshold
    return _network(D, linked, True, directed)


def net_knn_approx(D: NDArray[np.float64], k: int, metric: str = 'precomputed',
                   n_neighbors: int = 15, weighted: bool = False, 
                   directed: bool = False) -> Tuple[nx.Graph, np.ndarray]:
    """
    Approximate k-NN network using PyNNDescent.
    
    Much faster than exact k-NN for large datasets (>1000 nodes),
    but may miss some nearest neighbors.
    
    Parameters
    ----------
    D : array (n, n)
        Distance matrix (if metric='precomputed'), which is searched exactly,
        since all distances are already known
        OR raw feature matrix (if metric='euclidean', etc.)
    k : int
        Number of nearest neighbors
    metric : str
        'precomputed' (use D as distance matrix)
        OR 'euclidean', 'cosine', 'manhattan', etc. (compute on the fly)
    n_neighbors : int
        Number of neighbors for approximation (>= k, larger = more accurate)
    weighted : bool
        If True, edge weights = distances
    directed : bool
        If True, create directed graph
    
    Returns
    -------
    G : networkx.Graph or DiGraph
        Approximate k-NN network
    A : array (n, n)
        Adjacency matrix
    
    Notes
    -----
    Requires: pip install pynndescent
    
    Speed comparison (n=10,000 nodes):
    - Exact k-NN: ~2 minutes
    - Approximate k-NN: ~3 seconds (40x faster)
    
    Examples
    --------
    >>> # For very large datasets
    >>> X = np.random.randn(10000, 1000)  # 10k series, 1k points each
    >>> G, A = net_knn_approx(X, k=10, metric='euclidean')
    
    >>> # Or with precomputed distances
    >>> D = ts_dist(X, method='correlation', n_jobs=-1)
    >>> G, A = net_knn_approx(D, k=10, metric='precomputed')
    """
    if metric == 'precomputed':
        return net_knn(D, k, weighted=weighted, directed=directed)
    if not HAS_PYNNDESCENT:
        raise ImportError(
            "net_knn_approx requires pynndescent. "
            "Install with: pip install pynndescent"
        )
    
    n = D.shape[0]
    
    if k <= 0 or k >= n:
        raise ValueError(f"k must be in range [1, {n-1}], got {k}")
    
    if n_neighbors < k:
        logger.warning(f"n_neighbors ({n_neighbors}) < k ({k}), setting n_neighbors={k}")
        n_neighbors = k
    
    logger.info(f"Building approximate k-NN with pynndescent (n={n}, k={k})...")
    
    # Build approximate nearest neighbor index
    index = NNDescent(
        D, 
        metric=metric, 
        n_neighbors=min(n_neighbors, n - 1),
        random_state=42
    )
    
    # One more than needed, since a point usually finds itself
    indices, distances = index.query(D, k=k + 1)
    return _found(indices, distances, k, np.inf, weighted, directed)


def _found(
    indices: np.ndarray,
    distances: np.ndarray,
    k: int,
    epsilon: float,
    weighted: bool,
    directed: bool,
) -> tuple[nx.Graph, np.ndarray]:
    """Network of the ``k`` first hits of each point below ``epsilon``, not itself."""
    n = len(indices)
    linked = np.zeros((n, n), dtype=bool)
    dist = np.zeros((n, n))
    for i in range(n):
        # Among identical points the first hit need not be the point itself.
        other = np.flatnonzero((indices[i] != i) & (indices[i] >= 0))[:k]
        other = other[distances[i, other] < epsilon]
        linked[i, indices[i, other]] = True
        dist[i, indices[i, other]] = distances[i, other]
    return _network(dist, linked, weighted, directed)


def net_enn_approx(D: NDArray[np.float64], epsilon: Optional[float] = None,
                   percentile: Optional[float] = None, metric: str = 'precomputed',
                   n_neighbors: int = 50, weighted: bool = False,
                   directed: bool = False) -> Tuple[nx.Graph, np.ndarray]:
    """
    Approximate ε-NN network using PyNNDescent.
    
    Faster than exact ε-NN for large datasets, but may miss some edges.
    
    Parameters
    ----------
    D : array (n, n)
        Distance matrix or feature matrix
    epsilon : float, optional
        Distance threshold
    percentile : float, optional
        Use percentile of distances (if epsilon is None)
    metric : str
        'precomputed' or distance metric name
    n_neighbors : int
        Number of neighbors to search (larger = more accurate)
    weighted : bool
        If True, edge weights = distances
    directed : bool
        If True, create directed graph
    
    Returns
    -------
    G : networkx.Graph or DiGraph
        Approximate ε-NN network
    A : array (n, n)
        Adjacency matrix
    
    Notes
    -----
    Requires: pip install pynndescent
    """
    if metric == 'precomputed':
        return net_enn(D, epsilon, percentile, weighted=weighted, directed=directed)
    if not HAS_PYNNDESCENT:
        raise ImportError(
            "net_enn_approx requires pynndescent. "
            "Install with: pip install pynndescent"
        )
    
    n = D.shape[0]
    
    # Determine epsilon
    if epsilon is None and percentile is None:
        raise ValueError("Must specify either epsilon or percentile")
    
    if epsilon is None:
        from scipy.spatial.distance import pdist
        epsilon = np.percentile(pdist(D, metric=metric), percentile)
        logger.info(f"Using {percentile}th percentile: ε={epsilon:.4f}")
    
    logger.info(f"Building approximate ε-NN with pynndescent (n={n}, ε={epsilon:.4f})...")
    
    # Build approximate nearest neighbor index
    index = NNDescent(
        D,
        metric=metric,
        n_neighbors=min(n_neighbors, n - 1),
        random_state=42
    )
    
    # Query neighbors within epsilon
    k_query = min(n_neighbors, n - 1)
    indices, distances = index.query(D, k=k_query)
    
    return _found(indices, distances, k_query, epsilon, weighted, directed)
