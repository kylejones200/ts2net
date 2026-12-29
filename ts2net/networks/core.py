"""
Core network construction algorithms.

This module provides functions to construct networks from time series data
using various algorithms, including k-nearest neighbors, ε-nearest neighbors,
and weighted networks.
"""

from typing import Optional, Sequence, Callable, Tuple
import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform

# Optional dependencies
try:
    import pynndescent
except ImportError:
    pynndescent = None


def net_enn(
    D: np.ndarray, eps: float, names: Optional[Sequence[str]] = None
) -> nx.Graph:
    """
    Construct an ε-nearest neighbor (ε-NN) graph from a distance matrix.

    Args:
        D: Distance matrix of shape (n_samples, n_samples)
        eps: Distance threshold for connecting nodes
        names: Optional list of node names

    Returns:
        NetworkX graph representing the ε-NN network
    """
    n = D.shape[0]
    G = nx.Graph()

    # Add nodes
    if names is None:
        names = [f"n{i}" for i in range(n)]
    G.add_nodes_from(names)

    # Add edges
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= eps:
                G.add_edge(names[i], names[j], weight=D[i, j])

    return G


def net_knn(
    D: np.ndarray,
    k: int,
    names: Optional[Sequence[str]] = None,
    symmetrize: bool = True,
) -> nx.Graph:
    """
    Construct a k-nearest neighbor (k-NN) graph from a distance matrix.

    Args:
        D: Distance matrix of shape (n_samples, n_samples)
        k: Number of nearest neighbors to connect
        names: Optional list of node names
        symmetrize: If True, ensure the graph is undirected

    Returns:
        NetworkX graph representing the k-NN network
    """
    n = D.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must be in range [1, {n - 1}], got {k}")
    G = nx.Graph()

    # Add nodes
    if names is None:
        names = [f"n{i}" for i in range(n)]
    G.add_nodes_from(names)

    # For each node, find k nearest neighbors
    for i in range(n):
        apart = np.array(D[i], dtype=float)
        apart[i] = np.inf
        indices = np.argpartition(apart, k - 1)[:k]

        # Add edges
        for j in indices:
            G.add_edge(names[i], names[j], weight=D[i, j])

    # Symmetrize the graph if needed
    if symmetrize and not G.is_directed():
        G = G.to_undirected()

    return G


def net_weighted(
    D: np.ndarray,
    fn: Optional[Callable[[float], float]] = None,
    names: Optional[Sequence[str]] = None,
) -> nx.Graph:
    """
    Construct a fully connected weighted graph from a distance matrix.

    Args:
        D: Distance matrix of shape (n_samples, n_samples)
        fn: Weight function (default: 1/(1+d))
        names: Optional list of node names

    Returns:
        Weighted NetworkX graph
    """
    if fn is None:
        fn = lambda d: 1.0 / (1.0 + d)

    n = D.shape[0]
    G = nx.Graph()

    # Add nodes
    if names is None:
        names = [f"n{i}" for i in range(n)]
    G.add_nodes_from(names)

    # Add weighted edges
    for i in range(n):
        for j in range(i + 1, n):
            weight = fn(D[i, j])
            G.add_edge(names[i], names[j], weight=weight)

    return G


def net_knn_approx(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    names: Optional[Sequence[str]] = None,
    symmetrize: bool = True,
) -> nx.Graph:
    """
    Construct an approximate k-NN graph using pynndescent for large datasets.

    Args:
        X: Input data array of shape (n_samples, n_features)
        k: Number of nearest neighbors
        metric: Distance metric to use
        names: Optional list of node names
        symmetrize: If True, ensure the graph is undirected

    Returns:
        Approximate k-NN NetworkX graph
    """
    if pynndescent is None:
        raise ImportError("pynndescent is required for approximate nearest neighbors")

    n = X.shape[0]

    # Build the index and find nearest neighbors
    index = pynndescent.NNDescent(X, metric=metric)
    indices, distances = index.query(X, k=k + 1)  # k+1 because it includes self

    # Create graph
    G = nx.Graph()

    # Add nodes
    if names is None:
        names = [f"n{i}" for i in range(n)]
    G.add_nodes_from(names)

    # Add edges from nearest neighbors
    for i in range(n):
        # Among identical points the first hit need not be the point itself.
        found = [(j, d) for j, d in zip(indices[i], distances[i]) if j != i][:k]
        for j, d in found:
            G.add_edge(names[i], names[j], weight=d)

    # Symmetrize the graph if needed
    if symmetrize and not G.is_directed():
        G = G.to_undirected()

    return G


def weight_inv1p(d: float) -> float:
    """Weight function: 1/(1+d)"""
    return 1.0 / (1.0 + float(d))


def net_enn_approx(
    X: np.ndarray,
    target_density: float = 0.05,
    metric: str = "euclidean",
    names: Optional[Sequence[str]] = None,
) -> Tuple[nx.Graph, float]:
    """
    Construct an ε-NN graph with target density, from all pairwise distances.

    Args:
        X: Input data array of shape (n_samples, n_features)
        target_density: Target edge density (0-1)
        metric: Distance metric to use
        names: Optional list of node names

    Returns:
        Tuple of (ε-NN graph, actual density)
    """
    if not 0 < target_density <= 1:
        raise ValueError(f"target_density must lie in (0, 1], got {target_density}")
    apart = pdist(X, metric=metric)
    rank = max(1, round(target_density * len(apart))) - 1
    eps = np.partition(apart, rank)[rank]
    G = net_enn(squareform(apart), eps, names=names)
    return G, G.number_of_edges() / len(apart)
