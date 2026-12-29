"""
Unified graph visualization API for ts2net.

Provides TSGraph dataclass and builder functions for creating
visualization-ready graph objects with geometry and metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Literal, Optional, Tuple, Union

import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist, pdist

from ts2net.core.visibility.weights import compute_weight
from ts2net.core import embed as _embed


VisKind = Literal["hvg", "nvg", "bounded_nvg"]
WeightMode = Literal["none", "absdiff", "time_gap", "min_clearance", "slope"]
EpsMode = Literal["fraction_max", "percentile"]
Metric = Literal["euclidean", "sqeuclidean", "manhattan", "chebyshev"]
KnnMode = Literal["none", "mutual", "directed"]


@dataclass(frozen=True)
class TSGraph:
    """Container for a time-series-derived graph plus geometry and build metadata.

    Attributes:
        graph: NetworkX graph with node and edge attributes.
        pos: Optional 2D coordinates for nodes. Keys match graph nodes.
            Defaults to (t, x[t]) for visibility graphs.
        meta: Build metadata such as method, parameters, and data shape.
    """
    graph: Union[nx.Graph, nx.DiGraph]
    pos: Optional[Dict[int, np.ndarray]]
    meta: Dict[str, Any]


def build_visibility_graph(
    x: Union[np.ndarray, Iterable[float]],
    *,
    kind: VisKind = "hvg",
    directed: bool = False,
    weighted: Union[bool, WeightMode] = False,
    weight_mode: Optional[WeightMode] = None,
    limit: Optional[int] = None,
    max_edges: Optional[int] = None,
    max_edges_per_node: Optional[int] = None,
    max_memory_mb: Optional[int] = None,
    include_self_loops: bool = False,
    return_pos: bool = True,
    dtype: np.dtype = np.float64,
) -> TSGraph:
    """Construct HVG or NVG style graphs with optional direction and weights.

    Nodes map to time index i.
    Edge direction uses time forward orientation i -> j when i < j.
    Weights attach as edge attribute "weight".
    Distances and aux values attach as edge attributes when needed.

    Args:
        x: 1D series.
        kind: hvg, nvg, or bounded_nvg.
        directed: If True, emit a DiGraph and only time forward edges.
        weighted: False, True, or a string mode.
        weight_mode: Optional explicit mode. Overrides weighted when set.
        limit: Window limit for NVG variants.
        max_edges: Global cap for bounded_nvg.
        max_edges_per_node: Per node cap for bounded_nvg.
        max_memory_mb: Memory guard for bounded_nvg.
        include_self_loops: Rare. Default False.
        return_pos: If True, pos uses (t, x[t]) so plots match the series.
        dtype: Numeric dtype.

    Returns:
        TSGraph container with graph, pos, and meta.
    """
    x = np.asarray(x, dtype=dtype)
    n = int(x.shape[0])
    if n < 2:
        g = nx.DiGraph() if directed else nx.Graph()
        for i in range(n):
            g.add_node(i, t=i, x=float(x[i]))
        pos = {i: np.array([i, x[i]], dtype=dtype) for i in range(n)} if return_pos else None
        return TSGraph(graph=g, pos=pos, meta={"method": "visibility", "kind": kind})

    mode = _resolve_weight_mode(weighted=weighted, weight_mode=weight_mode)

    edges = _visibility_edges(
        x,
        kind=kind,
        limit=limit,
        max_edges=max_edges,
        max_edges_per_node=max_edges_per_node,
        max_memory_mb=max_memory_mb,
    )

    g: Union[nx.Graph, nx.DiGraph] = nx.DiGraph() if directed else nx.Graph()

    for i in range(n):
        g.add_node(i, t=i, x=float(x[i]))

    sight = "hvg" if kind == "hvg" else "nvg"
    for i, j in edges:
        if not include_self_loops and i == j:
            continue
        u, v = (i, j) if not directed else ((i, j) if i < j else (j, i))
        if u == v and not include_self_loops:
            continue

        attrs: Dict[str, Any] = {}
        if mode != "none":
            attrs["weight"] = compute_weight(x, u, v, mode, sight)
        g.add_edge(u, v, **attrs)

    pos = {i: np.array([i, x[i]], dtype=dtype) for i in range(n)} if return_pos else None
    meta = {
        "method": "visibility",
        "kind": kind,
        "directed": bool(directed),
        "weight_mode": mode,
        "limit": limit,
        "max_edges": max_edges,
        "max_edges_per_node": max_edges_per_node,
        "max_memory_mb": max_memory_mb,
        "n": n,
    }
    return TSGraph(graph=g, pos=pos, meta=meta)


def _resolve_weight_mode(*, weighted: Union[bool, WeightMode], weight_mode: Optional[WeightMode]) -> WeightMode:
    """Resolve weight mode from weighted flag and explicit weight_mode."""
    if weight_mode is not None:
        return weight_mode
    if weighted is True:
        return "absdiff"
    if weighted is False:
        return "none"
    return weighted


def _visibility_edges(
    x: np.ndarray,
    *,
    kind: VisKind,
    limit: Optional[int],
    max_edges: Optional[int],
    max_edges_per_node: Optional[int],
    max_memory_mb: Optional[int],
) -> np.ndarray:
    """Return array of undirected candidate edges as pairs (i, j)."""
    from ts2net.core.visibility.edges import visibility_edges
    
    if kind in ("hvg", "nvg"):
        edges, _ = visibility_edges(
            x,
            kind,
            limit=limit,
            max_edges=max_edges,
            max_edges_per_node=max_edges_per_node,
        )
        return edges
    
    if kind == "bounded_nvg":
        # For now, use same as nvg with limits
        # TODO: Implement proper bounded_nvg with memory checks
        return _visibility_edges(x, kind="nvg", limit=limit, 
                                max_edges=max_edges, 
                                max_edges_per_node=max_edges_per_node,
                                max_memory_mb=max_memory_mb)
    
    raise ValueError(f"Unknown kind {kind}")


def build_recurrence_graph(
    x: Union[np.ndarray, Iterable[float]],
    *,
    embed_dim: int = 3,
    delay: int = 1,
    eps: float = 0.2,
    eps_mode: EpsMode = "fraction_max",
    metric: Metric = "euclidean",
    exclude_diagonal: bool = True,
    theiler_window: int = 0,
    knn: int = 0,
    knn_mode: KnnMode = "none",
    weighted: bool = False,
    weight_mode: Literal["distance", "inverse_distance"] = "inverse_distance",
    return_pos: bool = True,
    node_id: Literal["time", "state"] = "time",
    dtype: np.dtype = np.float64,
) -> TSGraph:
    """Build an ε-recurrence network from a time series.

    You embed the series into state space, then connect nodes whose state vectors
    fall within an ε ball. This matches the style in recurrence-network figures
    where ε changes density.

    Args:
        x: 1D array-like of shape (n,) or array of shape (n, p) for multivariate.
        embed_dim: Embedding dimension m.
        delay: Delay τ in samples.
        eps: Threshold value. Interpreted by eps_mode.
        eps_mode: How to interpret eps.
            - "fraction_max": eps * max_pairwise_distance.
            - "percentile": eps is a percentile in [0, 100].
        metric: Distance metric in state space.
        exclude_diagonal: Leave out the edge of each state to itself.
        theiler_window: Exclude edges for ``0 < abs(i - j) <= theiler_window``, kNN
            edges included.
        knn: If > 0, also connect k nearest neighbors per node.
        knn_mode: How to apply knn edges.
            - "none": ignore knn parameter.
            - "mutual": keep only mutual kNN edges.
            - "directed": create directed kNN edges (returns DiGraph).
        weighted: Store weights on edges.
        weight_mode: Weight definition if weighted.
        return_pos: If True, return node positions as embedded vectors.
        node_id: Node labeling scheme.
            - "time": node id equals time index i.
            - "state": node id equals integer state index in embedding.
        dtype: Numeric dtype.

    Returns:
        TSGraph with:
            - graph nodes ordered by time index.
            - node attributes: "t" time index, "state" embedded vector.
            - edge attributes: "dist" and optionally "weight".
            - pos: embedded vectors (or None).
            - meta: method and parameters.
    """
    x = np.asarray(x, dtype=dtype)
    # A series is embedded. Rows of a table are states already.
    embedded = _embed(x, m=embed_dim, tau=delay) if x.ndim == 1 else x
    n_original, n_embedded = len(x), len(embedded)

    names = {"manhattan": "cityblock"}
    if metric not in ("euclidean", "sqeuclidean", "manhattan", "chebyshev"):
        raise ValueError(f"Unknown metric: {metric}")
    if weight_mode not in ("distance", "inverse_distance"):
        raise ValueError(f"Unknown weight_mode: {weight_mode}")
    if knn_mode not in ("none", "mutual", "directed"):
        raise ValueError(f"Unknown knn_mode: {knn_mode}")
    if knn >= n_embedded:
        raise ValueError(f"knn must be below the number of states, {n_embedded}")

    def blocks(size: int = 1000):
        """Distances from a block of states to all, without holding every pair."""
        for start in range(0, n_embedded, size):
            part = embedded[start : start + size]
            yield start, cdist(part, embedded, metric=names.get(metric, metric))

    if eps_mode == "fraction_max":
        eps_threshold = eps * max(dist.max() for _, dist in blocks())
    elif eps_mode == "percentile":
        # Of 2,000 states spread over the series when there are more
        few = embedded[np.unique(np.linspace(0, n_embedded - 1, 2000).astype(int))]
        eps_threshold = np.percentile(pdist(few, names.get(metric, metric)), eps)
    else:
        raise ValueError(f"Unknown eps_mode: {eps_mode}")

    is_directed = knn_mode == "directed"
    G: Union[nx.Graph, nx.DiGraph] = nx.DiGraph() if is_directed else nx.Graph()
    G.add_nodes_from(
        (i, {"t": i, "state": state.copy()}) for i, state in enumerate(embedded)
    )

    def link(i: int, j: int, dist: float, **attrs) -> None:
        attrs["dist"] = dist
        if weighted:
            attrs["weight"] = dist if weight_mode == "distance" else 1 / (1 + dist)
        G.add_edge(i, j, **attrs)

    nearest: list[dict[int, float]] = []
    for start, dist in blocks():
        for i, row in enumerate(dist, start):
            # Later states only, and back again when edges have a direction
            later = i + 1 + theiler_window
            for j in (later + np.flatnonzero(row[later:] <= eps_threshold)).tolist():
                link(i, j, float(row[j]))
                if is_directed:
                    link(j, i, float(row[j]))
            if knn > 0 and knn_mode != "none":
                row = row.copy()
                row[max(0, i - theiler_window) : later] = np.inf
                near = np.argsort(row, kind="stable")[:knn].tolist()
                nearest.append({j: float(row[j]) for j in near if np.isfinite(row[j])})
    for i, near in enumerate(nearest):
        for j, dist in near.items():
            if knn_mode == "directed" or i in nearest[j]:
                link(i, j, dist, knn=True)
    if not exclude_diagonal:
        for i in range(n_embedded):
            link(i, i, 0.0)

    pos: Optional[Dict[int, np.ndarray]] = None
    if return_pos:
        if embedded.shape[1] >= 2:
            pos = {i: embedded[i][:2] for i in range(n_embedded)}
        else:
            pos = {i: np.array([i, embedded[i][0]]) for i in range(n_embedded)}

    # Build metadata
    meta = {
        "method": "recurrence",
        "embed_dim": embed_dim,
        "delay": delay,
        "eps": eps,
        "eps_mode": eps_mode,
        "eps_threshold": float(eps_threshold),
        "metric": metric,
        "exclude_diagonal": exclude_diagonal,
        "theiler_window": theiler_window,
        "knn": knn,
        "knn_mode": knn_mode,
        "weighted": weighted,
        "weight_mode": weight_mode,
        "n_original": n_original,
        "n_embedded": n_embedded,
    }
    
    return TSGraph(graph=G, pos=pos, meta=meta)


def build_ordinal_partition_graph(
    x: Union[np.ndarray, Iterable[float]],
    *,
    embed_dim: int = 4,
    delay: int = 1,
    directed: bool = True,
    weighted: bool = True,
    include_self_loops: bool = True,
    tie_break: Literal["stable", "jitter"] = "stable",
    return_pos: bool = False,
    dtype: np.dtype = np.float64,
) -> TSGraph:
    """Build an ordinal partition network.

    Nodes represent permutation patterns. Directed edges represent observed
    transitions between patterns. Edge weight equals count or probability.

    Args:
        x: 1D time series.
        embed_dim: Embedding dimension d (order of permutation).
        delay: Time delay τ.
        directed: If True, create directed graph (default True).
        weighted: If True, edge weights are transition counts.
        include_self_loops: If True, allow self-transitions.
        tie_break: How to handle ties in permutation patterns.
            - "stable": Use stable sort (preserves order of ties).
            - "jitter": Rank equal values in a fixed random order.
        return_pos: If True, compute 2D positions for nodes (default False).
        dtype: Numeric dtype.

    Returns:
        TSGraph with:
            - graph: DiGraph (or Graph if directed=False) with pattern nodes.
            - node attribute "pattern": tuple[int, ...] representing permutation.
            - node attribute "count": occurrence count of pattern.
            - edge attribute "weight": transition count (if weighted).
            - pos: Optional 2D positions for visualization.
            - meta: Build parameters and statistics.
    """
    x = np.asarray(x, dtype=dtype)
    n = len(x)
    
    if n < embed_dim:
        raise ValueError(f"Series too short: n={n} < embed_dim={embed_dim}")
    
    # Equal values rank in order of time, or in a fixed random order.
    second = np.arange(n)
    if tie_break == "jitter":
        second = np.random.default_rng(42).permutation(n)
    
    # Embed time series
    embedded = _embed(x, m=embed_dim, tau=delay)
    keys = _embed(second, m=embed_dim, tau=delay)
    n_windows = len(embedded)
    
    # Extract ordinal patterns
    patterns = []
    pattern_to_node = {}
    node_to_pattern = {}
    pattern_counts = {}
    
    for window, key in zip(embedded, keys, strict=True):
        # Get permutation pattern (argsort gives ranks)
        pattern = tuple(np.lexsort((key, window)).tolist())
        patterns.append(pattern)
        
        # Track unique patterns
        if pattern not in pattern_to_node:
            node_id = len(pattern_to_node)
            pattern_to_node[pattern] = node_id
            node_to_pattern[node_id] = pattern
            pattern_counts[pattern] = 0
        
        pattern_counts[pattern] += 1
    
    # Build graph
    G: Union[nx.Graph, nx.DiGraph] = nx.DiGraph() if directed else nx.Graph()
    
    # Add nodes with attributes
    for pattern, node_id in pattern_to_node.items():
        G.add_node(
            node_id,
            pattern=pattern,
            count=pattern_counts[pattern],
        )
    
    # Build transition edges
    transition_counts: Dict[Tuple[int, int], int] = {}
    
    for i in range(n_windows - 1):
        source_pattern = patterns[i]
        target_pattern = patterns[i + 1]
        
        source_node = pattern_to_node[source_pattern]
        target_node = pattern_to_node[target_pattern]
        
        # Skip self-loops if not allowed
        if not include_self_loops and source_node == target_node:
            continue
        
        edge = (source_node, target_node)
        if not directed:
            edge = (min(edge), max(edge))
        transition_counts[edge] = transition_counts.get(edge, 0) + 1
    
    # Add edges with weights
    for (source, target), count in transition_counts.items():
        edge_attrs: Dict[str, Any] = {}
        if weighted:
            edge_attrs["weight"] = count
        G.add_edge(source, target, **edge_attrs)
    
    # Compute positions if requested
    pos: Optional[Dict[int, np.ndarray]] = None
    if return_pos:
        # Use a simple layout: circular or spring
        if len(G.nodes()) <= 50:
            pos = nx.spring_layout(G, k=1.5, iterations=50)
        else:
            pos = nx.circular_layout(G)
    
    # Build metadata
    meta = {
        "method": "ordinal_partition",
        "embed_dim": embed_dim,
        "delay": delay,
        "directed": directed,
        "weighted": weighted,
        "include_self_loops": include_self_loops,
        "tie_break": tie_break,
        "n_original": n,
        "n_windows": n_windows,
        "n_patterns": len(pattern_to_node),
        "n_edges": G.number_of_edges(),
    }
    
    return TSGraph(graph=G, pos=pos, meta=meta)


def optimal_lag(x: np.ndarray, max_lag: int = 50) -> int:
    """Estimate optimal time delay τ using first zero of autocorrelation.
    
    This is a simple heuristic: find the first lag where autocorrelation
    crosses zero. If no zero crossing, return lag with minimum autocorrelation.
    
    Args:
        x: 1D time series.
        max_lag: Maximum lag to consider.
        
    Returns:
        Optimal delay τ (in samples).
    """
    x = np.asarray(x, dtype=float).flatten()
    if np.ptp(x) == 0:
        raise ValueError("a constant series has no optimal lag")
    n = len(x)
    max_lag = min(max_lag, n // 4)  # Don't exceed reasonable bounds
    
    # Compute autocorrelation
    x_centered = x - np.mean(x)
    autocorr = np.correlate(x_centered, x_centered, mode='full')
    autocorr = autocorr[n - 1:] / autocorr[n - 1]  # Normalize
    
    # Find first zero crossing
    for lag in range(1, min(max_lag + 1, len(autocorr))):
        if autocorr[lag] <= 0:
            return lag
    
    # If no zero crossing, return lag with minimum autocorrelation
    min_idx = np.argmin(autocorr[1 : max_lag + 1]) + 1
    return int(min_idx)


def optimal_dim(
    x: np.ndarray,
    delay: int = 1,
    dim_range: Tuple[int, int] = (2, 8),
) -> int:
    """Estimate optimal embedding dimension d by maximizing OPN degree variance.
    
    This heuristic builds ordinal partition networks for different dimensions
    and selects the dimension that maximizes variance in the degree distribution.
    Higher variance suggests richer structure.
    
    Args:
        x: 1D time series.
        delay: Time delay τ (use optimal_lag if unsure).
        dim_range: (min_dim, max_dim) to search.
        
    Returns:
        Optimal embedding dimension d.
    """
    x = np.asarray(x).flatten()
    min_dim, max_dim = dim_range
    
    if min_dim < 2:
        min_dim = 2
    if max_dim > 10:
        max_dim = 10  # Cap for computational reasons
    
    variances = []
    dims = []
    
    for d in range(min_dim, max_dim + 1):
        try:
            # Build OPN for this dimension
            tsgraph = build_ordinal_partition_graph(
                x,
                embed_dim=d,
                delay=delay,
                weighted=False,
                return_pos=False,
            )
            
            # Compute degree variance
            degrees = [tsgraph.graph.degree(n) for n in tsgraph.graph.nodes()]
            if len(degrees) > 1:
                var = float(np.var(degrees))
            else:
                var = 0.0
            
            variances.append(var)
            dims.append(d)
        except (ValueError, MemoryError):
            # Skip dimensions that fail
            continue
    
    if not variances:
        # Fallback to middle of range
        return (min_dim + max_dim) // 2
    
    # Return dimension with maximum variance
    best_idx = np.argmax(variances)
    return dims[best_idx]
