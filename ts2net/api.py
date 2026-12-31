"""
ts2net public API — four graph builders and a factory function.

Primary interface:  ``builder.build(x)`` — builds and returns self.
Sklearn interface:  ``builder.fit_transform(x)`` — returns NetworkX graph.
Split interface:    ``builder.fit(x).transform()`` — deprecated; prefer build().

All builders share the same output methods after build():
  .n_nodes              int
  .n_edges              int
  .degree_sequence()    NDArray[int64]
  .adjacency_matrix()   sparse CSR (default) or dense
  .stats()              dict of summary metrics
  .as_networkx()        nx.Graph (optional; large graphs refused unless force=True)
"""


from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

from ._builder_api import SklearnBuildMixin
from ._validation import (
    _validate_and_clean_series,
    validate_output_mode,
    validate_series,
)
from .core.graph import ArrayGraph, Graph
from .core.recurrence_edges import phase_points, recurrence_edges
from .core.transition import TransitionNetwork as _TN_Old
from .core.transition import label_patterns
from .core.visibility.edges import sample_times, visibility_edges
from .core.visibility.nvg import edge_budget, resolve_horizon, warn_truncated
from .core.visibility.weights import edge_weights

# Re-export for backward compatibility (tests import from ts2net.api).
__all__ = [
    "HVG",
    "NVG",
    "RecurrenceNetwork",
    "TransitionNetwork",
    "build_network",
    "_validate_and_clean_series",
    "NetworkBuilder",
]
from .protocols import NetworkBuilder


def _as_output(full: Graph, output: str) -> Graph:
    """``full`` itself, or just its counts for "degrees" and "stats"."""
    if output == "edges":
        return full
    directed = full.directed
    graph = Graph(
        edges=[],
        n_nodes=full.n_nodes,
        directed=directed,
        weighted=full.weighted,
        _degrees=full.degree_sequence(),
        _in_degrees=full.in_degree_sequence() if directed else None,
        _out_degrees=full.out_degree_sequence() if directed else None,
    )
    graph._n_edges_cached = full.n_edges
    graph._weight_summary_cached = full.weight_summary()
    graph._n_loops_cached = full.n_loops()
    return graph


def _visibility_graph(
    x: NDArray[np.float64],
    edges: NDArray[np.int64],
    output: str,
    weight_mode: str | None,
    *,
    directed: bool = False,
    t: NDArray[np.float64] | None = None,
    kind: str = "hvg",
) -> Graph:
    """Wrap visibility edges as a graph holding what ``output`` promises."""
    weights = None
    if weight_mode is not None:
        weights = edge_weights(x, edges, weight_mode, t, kind)
    full = ArrayGraph(edges, len(x), directed=directed, weights=weights)
    return _as_output(full, output)


class HVG(SklearnBuildMixin):
    """
    Horizontal Visibility Graph (HVG).

    Two nodes i < j are connected if every intermediate value is strictly
    below the lower of the two endpoints::

        x[k] < min(x[i], x[j])  for all i < k < j

    Complexity: O(n) time and space (monotone stack algorithm).

    Key invariants (random i.i.d. series):
    - Mean degree → 4 as n → ∞  (Luque et al. 2009)
    - Degree distribution follows P(k) ~ (1/3)(2/3)^(k-2) for k ≥ 2

    Parameters
    ----------
    weighted : bool
        Edge weights = abs(y_i - y_j)
    limit : int, optional
        Maximum temporal distance between connected nodes.  ``None`` means
        unconstrained (default).  Useful for very long series where distant
        connections are not meaningful.
    output : {"edges", "degrees", "stats"}, default "edges"
        ``"edges"`` stores the full edge list; ``"degrees"`` stores only the
        degree sequence (fast, low memory); ``"stats"`` stores only summary
        statistics (lowest memory).
    directed : bool, default False
        Produce a directed graph with edges pointing forward in time
        (i → j for i < j).  Enables irreversibility analysis.

    References
    ----------
    Luque, B., Lacasa, L., Ballesteros, F., & Luque, J. (2009). Horizontal
    visibility graphs: Exact results for random time series. *Physical Review
    E*, 80(4), 046103. https://doi.org/10.1103/PhysRevE.80.046103

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net import HVG
    >>> x = np.random.randn(1000)
    >>> hvg = HVG().build(x)          # build() returns self for chaining
    >>> print(hvg.n_nodes, hvg.n_edges)
    >>> degrees = hvg.degree_sequence()
    >>> A = hvg.adjacency_matrix()    # sparse CSR by default
    >>> G_nx = hvg.as_networkx()  # Optional
    """

    _builder_name = "HVG"

    def __init__(self, weighted: bool | str = False, limit: int | None = None,
                 only_degrees: bool = False, output: str = "edges", directed: bool = False,
                 weight_mode: str | None = None):
        """
        Parameters
        ----------
        weighted : bool or str, default False
            If True, use "absdiff" weight mode. If str, use that weight mode.
            Valid modes: "absdiff", "time_gap", "slope", "min_clearance"
        weight_mode : str, optional
            Explicit weight mode (overrides weighted if provided).
            Valid modes: "absdiff", "time_gap", "slope", "min_clearance"
        limit : int, optional
            Maximum temporal distance
        only_degrees : bool
            DEPRECATED: Use output="degrees" instead. Performance mode - skip edge storage
        output : str, default "edges"
            Output mode: "edges" (full edge list), "degrees" (degree sequence only),
            or "stats" (summary statistics only, most memory efficient)
        directed : bool, default False
            If True, create directed graph with edges forward in time (i → j where i < j).
            Enables irreversibility analysis useful for fault detection in time series.
        """
        # Resolve weight mode
        if weight_mode is not None:
            self.weight_mode = weight_mode
            self.weighted = True
        elif isinstance(weighted, str):
            self.weight_mode = weighted
            self.weighted = True
        elif weighted is True:
            self.weight_mode = "absdiff"  # Default mode
            self.weighted = True
        else:
            self.weight_mode = None
            self.weighted = False
        self.limit = limit
        self.directed = directed
        # Backward compatibility
        if only_degrees:
            self.output = "degrees"
        else:
            self.output = validate_output_mode(output, "HVG")
        self._graph = None
        self._x = None  # Store series for weight recomputation

    def build(self, x: NDArray[np.float64]) -> "HVG":
        """
        Build HVG from time series.

        Equivalent to ``fit(x)``; returns ``self`` for method chaining.

        Parameters
        ----------
        x : array-like of shape (n,)
            Input time series.

        Returns
        -------
        self : HVG
        """
        # Validate and clean input (handles dtype contamination)
        x = validate_series(x, "HVG")
        self._x = x.copy()  # Store for weight recomputation

        edges, _ = visibility_edges(x, "hvg", limit=self.limit)
        self._graph = _visibility_graph(
            x, edges, self.output, self.weight_mode, directed=self.directed
        )
        self._fitted = True
        return self

    @property
    def edges(self):
        """Edge list (None if output='degrees' or 'stats')"""
        self._ensure_built()
        if self.output in ("degrees", "stats"):
            return None
        return self._graph.edges

    @property
    def n_nodes(self):
        """Number of nodes"""
        self._ensure_built()
        return self._graph.n_nodes

    @property
    def n_edges(self):
        """Number of edges"""
        self._ensure_built()
        return self._graph.n_edges

    def degree_sequence(self) -> NDArray[np.int64]:
        """
        Node degree sequence.

        Returns
        -------
        d : NDArray[int64] of shape (n_nodes,)
            Out-degree for directed graphs; total degree for undirected.
        """
        self._ensure_built()
        return self._graph.degree_sequence()

    def in_degree_sequence(self):
        """In-degree sequence (only valid for directed graphs)"""
        self._ensure_built()
        if not self.directed:
            raise ValueError("in_degree_sequence() only valid for directed graphs")
        return self._graph.in_degree_sequence()

    def out_degree_sequence(self):
        """Out-degree sequence (only valid for directed graphs)"""
        self._ensure_built()
        if not self.directed:
            raise ValueError("out_degree_sequence() only valid for directed graphs")
        return self._graph.out_degree_sequence()

    def stats(self, include_triangles: bool = False) -> dict:
        """Summary statistics (memory efficient, no dense matrix)"""
        self._ensure_built()
        return self._graph.summary(include_triangles=include_triangles)

    def network_metrics(
        self,
        include: list[str] | None = None,
        sample_size: int | None = None,
        **kwargs
    ) -> dict:
        """
        Compute advanced network metrics (clustering, path lengths, modularity).
        
        Parameters
        ----------
        include : list, optional
            Metrics to include: ["clustering", "path_lengths", "modularity"]
            If None, includes all metrics
        sample_size : int, optional
            For large graphs, sample nodes/pairs for expensive computations
        **kwargs
            Additional arguments passed to metric functions (e.g., method, weight, resolution, seed)
        
        Returns
        -------
        dict
            Dictionary with network metrics:
            - Clustering: avg_clustering, transitivity
            - Path lengths: avg_path_length, diameter, radius
            - Modularity: modularity, n_communities
        
        Examples
        --------
        >>> from ts2net import HVG
        >>> import numpy as np
        >>> x = np.random.randn(100)
        >>> hvg = HVG()
        >>> hvg.build(x)
        >>> metrics = hvg.network_metrics()
        >>> print(f"Clustering: {metrics['avg_clustering']:.3f}")
        >>> print(f"Avg path length: {metrics['avg_path_length']:.3f}")
        >>> print(f"Modularity: {metrics['modularity']:.3f}")
        """
        self._ensure_built()
        return self._graph.network_metrics(include=include, sample_size=sample_size, **kwargs)

    def test_significance(
        self,
        metric: str = "density",
        method: str = "shuffle",
        n_surrogates: int = 200,
        alpha: float = 0.05,
        rng: np.random.Generator | None = None,
        **kwargs
    ):
        """
        Test significance of a network metric against null distribution.
        
        Parameters
        ----------
        metric : str, default "density"
            Metric to test. Options: "density", "deg_mean", "deg_std", 
            "avg_clustering", "assortativity", or any key from stats()
        method : str, default "shuffle"
            Surrogate generation method: "shuffle", "phase", "circular", "iaaft", "block_bootstrap"
        n_surrogates : int, default 200
            Number of surrogate series to generate
        alpha : float, default 0.05
            Significance level (two-tailed)
        rng : np.random.Generator, optional
            Random number generator
        **kwargs
            Additional arguments for surrogate generation (e.g., block_size for block_bootstrap)
        
        Returns
        -------
        result : NetworkSignificanceResult
            Significance test result
        
        Examples
        --------
        >>> from ts2net import HVG
        >>> import numpy as np
        >>> x = np.random.randn(100)
        >>> hvg = HVG()
        >>> hvg.build(x)
        >>> result = hvg.test_significance(metric="density", method="phase", n_surrogates=100)
        >>> print(result)
        """
        from .stats.null_models import compute_network_metric_significance

        self._ensure_built()

        if self._x is None:
            raise ValueError("Cannot test significance: original time series not stored")

        # Create metric function
        def metric_fn(ts):
            hvg_temp = HVG(
                weighted=self.weighted,
                weight_mode=self.weight_mode,
                limit=self.limit,
                directed=self.directed,
                output=self.output
            )
            hvg_temp.build(ts)
            stats = hvg_temp.stats()
            if metric not in stats:
                raise ValueError(f"Unknown metric: {metric}. Available: {list(stats.keys())}")
            return float(stats[metric])

        return compute_network_metric_significance(
            self._x,
            metric_fn,
            method=method,
            n_surrogates=n_surrogates,
            alpha=alpha,
            metric_name=metric,
            rng=rng,
            **kwargs
        )

    def adjacency_matrix(
        self, format: str = "sparse"
    ) -> "csr_matrix | coo_matrix | NDArray[np.float64]":
        """
        Adjacency matrix.

        Parameters
        ----------
        format : {"sparse", "coo", "dense"}, default "sparse"
            ``"sparse"`` returns a SciPy CSR matrix.
            ``"coo"`` returns a SciPy COO matrix.
            ``"dense"`` returns a NumPy array; **refused** for n > 50 000
            nodes (would require ≥ 20 GB RAM).

        Returns
        -------
        A : csr_matrix | coo_matrix | ndarray
            Symmetric adjacency matrix of shape (n_nodes, n_nodes).
        """
        self._ensure_built()
        return self._graph.adjacency_matrix(format=format)

    def edges_coo(
        self,
    ) -> "tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]":
        """
        Edge list in COO (coordinate) format.

        Returns
        -------
        rows : NDArray[int64]  — source node indices
        cols : NDArray[int64]  — target node indices
        weights : NDArray[float64] or None — edge weights (None if unweighted)
        """
        self._ensure_built()
        return self._graph.edges_coo()

    def as_networkx(self, force: bool = False) -> nx.Graph:
        """
        Convert to a NetworkX graph.

        Parameters
        ----------
        force : bool, default False
            If False, raises for n > 200 000 nodes to prevent accidental
            allocation of very large objects.

        Returns
        -------
        G : nx.Graph or nx.DiGraph
        """
        self._ensure_built()
        return self._graph.as_networkx(force=force)


class NVG(SklearnBuildMixin):
    """
    Natural Visibility Graph (NVG).

    Two nodes i < j are connected if the straight line between (i, x[i]) and
    (j, x[j]) lies strictly above all intermediate data points::

        x[k] < x[i] + (x[j] - x[i]) * (k - i) / (j - i)  for all i < k < j

    Decimal data gives the graph of the decimals, so 0.2, 0.3, 0.4 are in line
    as 2, 3, 4 are. Pass ``t`` to :meth:`build` for uneven sampling.

    NVG is a superset of HVG: every HVG edge is also an NVG edge.

    Complexity: O(n log n) expected on irregular series, O(n²) at worst on a
    long smooth trend. Runs in parallel.

    Parameters
    ----------
    weighted : bool or str, default False
        See HVG for weight mode options.
    limit : int, optional
        Horizon limit — maximum temporal distance between connected nodes.
        **Recommended for series > 10 000 points** (2 000–5 000 suggested).
    output : {"edges", "degrees", "stats"}, default "edges"
        Controls what is stored after build().

    References
    ----------
    Lacasa, L., Luque, B., Ballesteros, F., Luque, J., & Nuño, J. C. (2008).
    From time series to complex networks: The visibility graph. *PNAS*,
    105(13), 4972–4975. https://doi.org/10.1073/pnas.0709247105

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net import NVG
    >>> x = np.random.randn(500)
    >>> nvg = NVG(limit=500).build(x)
    >>> print(nvg.n_nodes, nvg.n_edges)
    """

    _builder_name = "NVG"

    def __init__(self, weighted: bool | str = False, limit: int | None = None,
                 only_degrees: bool = False, output: str = "edges",
                 max_edges: int | None = None, max_edges_per_node: int | None = None,
                 max_memory_mb: float | None = None, weight_mode: str | None = None):
        """
        Parameters
        ----------
        weighted : bool or str, default False
            If True, use "absdiff" weight mode. If str, use that weight mode.
            Valid modes: "absdiff", "time_gap", "slope", "min_clearance"
        weight_mode : str, optional
            Explicit weight mode (overrides weighted if provided).
            Valid modes: "absdiff", "time_gap", "slope", "min_clearance"
        limit : int, optional
            Maximum temporal distance (horizon limit, critical scale control)
        only_degrees : bool
            DEPRECATED: Use output="degrees" instead
        output : str, default "edges"
            Output mode: "edges", "degrees", or "stats"
        max_edges : int, optional
            Maximum total edges (safety cap)
        max_edges_per_node : int, optional
            Maximum edges per node (additional scale control)
        max_memory_mb : float, optional
            Maximum memory in MB (converted to max_edges estimate)
        """
        # Resolve weight mode (same logic as HVG)
        if weight_mode is not None:
            self.weight_mode = weight_mode
            self.weighted = True
        elif isinstance(weighted, str):
            self.weight_mode = weighted
            self.weighted = True
        elif weighted is True:
            self.weight_mode = "absdiff"  # Default mode
            self.weighted = True
        else:
            self.weight_mode = None
            self.weighted = False

        self.limit = limit
        if only_degrees:
            self.output = "degrees"
        else:
            self.output = validate_output_mode(output, "NVG")
        self.max_edges = edge_budget(max_edges, max_memory_mb)
        self.max_edges_per_node = max_edges_per_node
        self._graph = None
        self._x = None  # Store series for weight recomputation

    def build(self, x: NDArray[np.float64], t: Any = None) -> "NVG":
        """
        Build NVG from time series.

        Equivalent to ``fit(x)``; returns ``self`` for method chaining.

        Parameters
        ----------
        x : array-like of shape (n,)
            Input time series.
        t : array-like of shape (n,), optional
            Increasing sample times, as numbers or dates. Samples are taken to be
            evenly spaced if omitted, and missing values then close up, which
            moves everything after them. With ``t`` they leave a gap. ``limit``
            counts samples either way, and the weights ``"time_gap"`` and
            ``"slope"`` are in units of ``t`` (for dates, their common step).

        Returns
        -------
        self : NVG
        """
        if t is not None:
            values = np.asarray(x, dtype=np.float64)
            t = sample_times(t, len(values))[np.isfinite(values)]
        # Validate and clean input (handles dtype contamination)
        x = validate_series(x, "NVG")
        self._x = x.copy()  # Store for weight recomputation

        edges, truncated = visibility_edges(
            x,
            "nvg",
            limit=resolve_horizon(self.limit, len(x)),
            max_edges=self.max_edges,
            max_edges_per_node=self.max_edges_per_node,
            t=t,
        )
        if truncated:
            warn_truncated(self.max_edges)
        self._graph = _visibility_graph(
            x, edges, self.output, self.weight_mode, t=t, kind="nvg"
        )
        self._fitted = True
        return self

    @property
    def edges(self):
        self._ensure_built()
        if self.output in ("degrees", "stats"):
            return None
        return self._graph.edges

    @property
    def n_nodes(self) -> int:
        """Number of nodes (equals length of input series)."""
        self._ensure_built()
        return self._graph.n_nodes

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        self._ensure_built()
        return self._graph.n_edges

    def degree_sequence(self) -> NDArray[np.int64]:
        """Node degree sequence — shape (n_nodes,)."""
        self._ensure_built()
        return self._graph.degree_sequence()

    def stats(self, include_triangles: bool = False) -> dict:
        """Summary statistics (no dense matrix required)."""
        self._ensure_built()
        return self._graph.summary(include_triangles=include_triangles)

    def network_metrics(
        self,
        include: list[str] | None = None,
        sample_size: int | None = None,
        **kwargs
    ) -> dict:
        """
        Compute advanced network metrics (clustering, path lengths, modularity).
        
        Parameters
        ----------
        include : list, optional
            Metrics to include: ["clustering", "path_lengths", "modularity"]
            If None, includes all metrics
        sample_size : int, optional
            For large graphs, sample nodes/pairs for expensive computations
        **kwargs
            Additional arguments passed to metric functions (e.g., method, weight, resolution, seed)
        
        Returns
        -------
        dict
            Dictionary with network metrics:
            - Clustering: avg_clustering, transitivity
            - Path lengths: avg_path_length, diameter, radius
            - Modularity: modularity, n_communities
        
        Examples
        --------
        >>> from ts2net import HVG
        >>> import numpy as np
        >>> x = np.random.randn(100)
        >>> hvg = HVG()
        >>> hvg.build(x)
        >>> metrics = hvg.network_metrics()
        >>> print(f"Clustering: {metrics['avg_clustering']:.3f}")
        >>> print(f"Avg path length: {metrics['avg_path_length']:.3f}")
        >>> print(f"Modularity: {metrics['modularity']:.3f}")
        """
        self._ensure_built()
        return self._graph.network_metrics(include=include, sample_size=sample_size, **kwargs)

    def test_significance(
        self,
        metric: str = "density",
        method: str = "shuffle",
        n_surrogates: int = 200,
        alpha: float = 0.05,
        rng: np.random.Generator | None = None,
        **kwargs
    ):
        """
        Test significance of a network metric against null distribution.
        
        Parameters
        ----------
        metric : str, default "density"
            Metric to test. Options: "density", "deg_mean", "deg_std", 
            "avg_clustering", "assortativity", or any key from stats()
        method : str, default "shuffle"
            Surrogate generation method: "shuffle", "phase", "circular", "iaaft", "block_bootstrap"
        n_surrogates : int, default 200
            Number of surrogate series to generate
        alpha : float, default 0.05
            Significance level (two-tailed)
        rng : np.random.Generator, optional
            Random number generator
        **kwargs
            Additional arguments for surrogate generation (e.g., block_size for block_bootstrap)
        
        Returns
        -------
        result : NetworkSignificanceResult
            Significance test result
        
        Examples
        --------
        >>> from ts2net import NVG
        >>> import numpy as np
        >>> x = np.random.randn(100)
        >>> nvg = NVG()
        >>> nvg.build(x)
        >>> result = nvg.test_significance(metric="density", method="phase", n_surrogates=100)
        >>> print(result)
        """
        from .stats.null_models import compute_network_metric_significance

        self._ensure_built()

        if self._x is None:
            raise ValueError("Cannot test significance: original time series not stored")

        # Create metric function
        def metric_fn(ts):
            nvg_temp = NVG(
                weighted=self.weighted,
                weight_mode=self.weight_mode,
                limit=self.limit,
                max_edges=self.max_edges,
                max_edges_per_node=self.max_edges_per_node,
                output=self.output
            )
            nvg_temp.build(ts)
            stats = nvg_temp.stats()
            if metric not in stats:
                raise ValueError(f"Unknown metric: {metric}. Available: {list(stats.keys())}")
            return float(stats[metric])

        return compute_network_metric_significance(
            self._x,
            metric_fn,
            method=method,
            n_surrogates=n_surrogates,
            alpha=alpha,
            metric_name=metric,
            rng=rng,
            **kwargs
        )

    def adjacency_matrix(
        self, format: str = "sparse"
    ) -> "csr_matrix | coo_matrix | NDArray[np.float64]":
        """
        Adjacency matrix.

        Parameters
        ----------
        format : {"sparse", "coo", "dense"}, default "sparse"
            ``"sparse"`` returns a SciPy CSR matrix.
            ``"coo"`` returns a SciPy COO matrix.
            ``"dense"`` returns a NumPy array; **refused** for n > 50 000
            nodes (would require ≥ 20 GB RAM).

        Returns
        -------
        A : csr_matrix | coo_matrix | ndarray
            Symmetric adjacency matrix of shape (n_nodes, n_nodes).
        """
        self._ensure_built()
        return self._graph.adjacency_matrix(format=format)

    def edges_coo(
        self,
    ) -> "tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]":
        """
        Edge list in COO (coordinate) format.

        Returns
        -------
        rows : NDArray[int64]  — source node indices
        cols : NDArray[int64]  — target node indices
        weights : NDArray[float64] or None — edge weights (None if unweighted)
        """
        self._ensure_built()
        return self._graph.edges_coo()

    def as_networkx(self, force: bool = False) -> nx.Graph:
        """
        Convert to a NetworkX graph.

        Parameters
        ----------
        force : bool, default False
            If False, raises for n > 200 000 nodes to prevent accidental
            allocation of very large objects.

        Returns
        -------
        G : nx.Graph or nx.DiGraph
        """
        self._ensure_built()
        return self._graph.as_networkx(force=force)


class RecurrenceNetwork(SklearnBuildMixin):
    """
    Recurrence Network.

    A recurrence network is derived from a recurrence plot.  After
    delay-embedding the series into an m-dimensional phase space, two
    states i, j are connected if their distance falls below a threshold
    (``rule="epsilon"``) or if one is among the other's k nearest neighbours
    (``rule="knn"``).

    Parameters
    ----------
    m : int, optional
        Embedding dimension.  ``None`` means no embedding (1-D, i.e., the
        raw series is used as the phase-space trajectory).  Otherwise the
        network has ``n - (m - 1) * tau`` nodes, and node ``i`` is the state
        that begins at sample ``i``.
    tau : int, default 1
        Time delay for Takens embedding.
    rule : {"knn", "epsilon", "radius"}, default "knn"
        ``"knn"`` connects each point to its *k* nearest neighbours.
        ``"epsilon"``, also spelled ``"radius"``, connects all pairs at most
        *epsilon* apart.
    k : int, default 5
        Number of nearest neighbours (``rule="knn"`` only).
    epsilon : float, default 0.1
        Recurrence threshold (``rule="epsilon"`` only).
    metric : str, default "euclidean"
        ``"euclidean"``, ``"manhattan"`` or ``"chebyshev"``.
    output : {"edges", "degrees", "stats"}, default "edges"
        Controls what is stored after build().

    References
    ----------
    Marwan, N., Donges, J. F., Zou, Y., Donner, R. V., & Kurths, J. (2009).
    Complex network approach for recurrence analysis of time series.
    *Physics Letters A*, 373(46), 4246–4254.
    https://doi.org/10.1016/j.physleta.2009.09.042

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net import RecurrenceNetwork
    >>> x = np.sin(np.linspace(0, 8*np.pi, 300)) + 0.1*np.random.randn(300)
    >>> rn = RecurrenceNetwork(rule="epsilon", epsilon=0.3).build(x)
    >>> print(rn.n_nodes, rn.n_edges)
    """

    _builder_name = "RecurrenceNetwork"

    def __init__(self, m: int | None = None, tau: int = 1, rule: str = 'knn',
                 k: int = 5, epsilon: float = 0.1, metric: str = 'euclidean',
                 only_degrees: bool = False, output: str = "edges"):
        """
        Parameters
        ----------
        m : int, optional
            Embedding dimension
        tau : int
            Time delay
        rule : str
            'knn', 'epsilon', 'radius'
        k : int
            Neighbors for k-NN
        epsilon : float
            Threshold for epsilon-recurrence
        metric : str
            Distance metric
        only_degrees : bool
            DEPRECATED: Use output="degrees" instead
        output : str, default "edges"
            Output mode: "edges", "degrees", or "stats"
        """
        self.m = m
        self.tau = tau
        self.rule = rule
        self.k = k
        self.epsilon = epsilon
        self.metric = metric
        if only_degrees:
            self.output = "degrees"
        else:
            self.output = validate_output_mode(output, "RecurrenceNetwork")
        if m is not None and m < 1:
            raise ValueError(f"m must be at least 1, got {m}")
        if tau < 1:
            raise ValueError(f"tau must be at least 1, got {tau}")
        self._graph = None

    def build(self, x: NDArray[np.float64]) -> "RecurrenceNetwork":
        """
        Build recurrence network from time series.

        Parameters
        ----------
        x : array-like of shape (n,)
            Input time series.

        Returns
        -------
        self : RecurrenceNetwork
        """
        # Validate and clean input (handles dtype contamination)
        x = validate_series(x, "RecurrenceNetwork")

        points = phase_points(x, self.m, self.tau)
        edges = recurrence_edges(
            points,
            rule=self.rule,
            k=self.k,
            epsilon=self.epsilon,
            metric=self.metric,
        )
        self._graph = _as_output(ArrayGraph(edges, len(points)), self.output)
        self._fitted = True
        return self

    @property
    def edges(self):
        self._ensure_built()
        if self.output in ("degrees", "stats"):
            return None
        return self._graph.edges

    @property
    def n_nodes(self) -> int:
        """Number of states, ``n - (m - 1) * tau`` for a series of length n."""
        self._ensure_built()
        return self._graph.n_nodes

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        self._ensure_built()
        return self._graph.n_edges

    def degree_sequence(self) -> NDArray[np.int64]:
        """Node degree sequence — shape (n_nodes,)."""
        self._ensure_built()
        return self._graph.degree_sequence()

    def stats(self, include_triangles: bool = False) -> dict:
        """Summary statistics (no dense matrix required)."""
        self._ensure_built()
        return self._graph.summary(include_triangles=include_triangles)

    def adjacency_matrix(
        self, format: str = "sparse"
    ) -> "csr_matrix | coo_matrix | NDArray[np.float64]":
        """
        Adjacency matrix.

        Parameters
        ----------
        format : {"sparse", "coo", "dense"}, default "sparse"
            ``"sparse"`` returns a SciPy CSR matrix.
            ``"coo"`` returns a SciPy COO matrix.
            ``"dense"`` returns a NumPy array; **refused** for n > 50 000
            nodes (would require ≥ 20 GB RAM).

        Returns
        -------
        A : csr_matrix | coo_matrix | ndarray
            Symmetric adjacency matrix of shape (n_nodes, n_nodes).
        """
        self._ensure_built()
        return self._graph.adjacency_matrix(format=format)

    def edges_coo(
        self,
    ) -> "tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]":
        """
        Edge list in COO (coordinate) format.

        Returns
        -------
        rows : NDArray[int64]  — source node indices
        cols : NDArray[int64]  — target node indices
        weights : NDArray[float64] or None — edge weights (None if unweighted)
        """
        self._ensure_built()
        return self._graph.edges_coo()

    def as_networkx(self, force: bool = False) -> nx.Graph:
        """
        Convert to a NetworkX graph.

        Parameters
        ----------
        force : bool, default False
            If False, raises for n > 200 000 nodes to prevent accidental
            allocation of very large objects.

        Returns
        -------
        G : nx.Graph or nx.DiGraph
        """
        self._ensure_built()
        return self._graph.as_networkx(force=force)


class TransitionNetwork(SklearnBuildMixin):
    """
    Transition Network (Ordinal Partition Network).

    The time series is symbolised — each subsequence of length ``order``
    is mapped to its rank-order pattern (an ordinal pattern).  A directed
    graph is then built where nodes are distinct patterns and a weighted
    edge (i → j) records how often pattern i is immediately followed by
    pattern j.

    The resulting graph captures the Markov-like transition dynamics of the
    series and is sensitive to nonlinear structure invisible to linear
    methods.

    Parameters
    ----------
    symbolizer : {"ordinal", "equal_width", "equal_freq"}
        How to discretise the series into symbolic states.
        ``"ordinal"`` (default) uses rank-order patterns — invariant to
        monotone transformations and well-studied analytically.
    order : int, default 3
        Pattern length.  ``order=3`` gives 3! = 6 possible patterns.  With the
        binned symbolizers, the number of bins in a row that make up a node.  Larger values capture longer-range dependencies at the
        cost of sparsity (and needing longer series).
    delay : int, default 1
        Sampling delay for pattern extraction.
    memory : int, optional
        Symbols in a row that make up a node, 1 for ordinal patterns and
        ``order`` for bins if omitted.
    output : {"edges", "degrees", "stats"}, default "edges"
        Controls what is stored after build().

    References
    ----------
    Small, M. (2013). Complex networks from time series: Capturing
    nonlinear dynamics. *Chaos*, 23(3), 033127.
    https://doi.org/10.1063/1.4818261

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net import TransitionNetwork
    >>> x = np.random.randn(500)
    >>> tn = TransitionNetwork(order=3).build(x)
    >>> print(tn.n_nodes, tn.n_edges)   # nodes = distinct patterns, directed
    """

    _builder_name = "TransitionNetwork"

    def __init__(self, symbolizer: str = 'ordinal', order: int = 3, delay: int = 1,
                 tie_rule: str = 'stable', bins: int = 5, normalize: bool = True,
                 sparse: bool = False, only_degrees: bool = False, output: str = "edges",
                 memory: int | None = None):
        """
        Parameters
        ----------
        symbolizer : str
            Symbolization method
        order : int
            Order of patterns
        delay : int
            Time delay
        tie_rule : str
            How to handle ties
        bins : int
            Number of bins
        normalize : bool
            Normalize input
        sparse : bool
            DEPRECATED: Adjacency matrices are always sparse now
        only_degrees : bool
            DEPRECATED: Use output="degrees" instead
        output : str, default "edges"
            Output mode: "edges", "degrees", or "stats"
        memory : int, optional
            Symbols per node
        """
        self.memory = memory
        self.symbolizer = symbolizer
        self.order = order
        self.delay = delay
        self.tie_rule = tie_rule
        self.bins = bins
        self.normalize = normalize
        self.sparse = sparse
        if only_degrees:
            self.output = "degrees"
        else:
            self.output = validate_output_mode(output, "TransitionNetwork")
        # Map parameters to old implementation (doesn't accept normalize or sparse)
        self._impl = _TN_Old(
            symbolizer=symbolizer, order=order, delay=delay,
            tie_rule=tie_rule, bins=bins, memory=memory
        )
        self._graph = None
        self._states = None

    def build(self, x: NDArray[np.float64]) -> "TransitionNetwork":
        """
        Build transition network from time series.

        Parameters
        ----------
        x : array-like of shape (n,)
            Input time series.

        Returns
        -------
        self : TransitionNetwork
        """
        # Validate and clean input (handles dtype contamination)
        x = validate_series(x, "TransitionNetwork")

        states, edges, counts = self._impl.fit(x).count()
        self._states = states
        full = ArrayGraph(
            edges, len(states), directed=True, weights=counts.astype(np.float64)
        )
        self._graph = _as_output(full, self.output)
        self._fitted = True
        return self

    @property
    def states(self) -> list[tuple]:
        """
        What each node stands for, in node order.

        An ordinal node is a pattern, the positions of its samples from lowest to
        highest, so ``(0, 1, 2)`` is a rise. A binned node is its bins in order.
        With ``memory`` above 1 an ordinal node is a tuple of patterns.
        """
        self._ensure_built()
        rows = [tuple(row) for row in self._states.tolist()]
        if self.symbolizer != "ordinal":
            return rows
        _, patterns = label_patterns(self._impl.X_, self.order, self.delay)
        named = [tuple(patterns[k] for k in row) for row in rows]
        return named if self.memory not in (None, 1) else [row[0] for row in named]

    @property
    def edges(self):
        self._ensure_built()
        if self.output in ("degrees", "stats"):
            return None
        return self._graph.edges

    @property
    def n_nodes(self) -> int:
        """Number of distinct states."""
        self._ensure_built()
        return self._graph.n_nodes

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        self._ensure_built()
        return self._graph.n_edges

    def degree_sequence(self) -> NDArray[np.int64]:
        """Node degree sequence — shape (n_nodes,)."""
        self._ensure_built()
        return self._graph.degree_sequence()

    def stats(self, include_triangles: bool = False) -> dict:
        """Summary statistics (no dense matrix required)."""
        self._ensure_built()
        return self._graph.summary(include_triangles=include_triangles)

    def adjacency_matrix(
        self, format: str = "sparse"
    ) -> "csr_matrix | coo_matrix | NDArray[np.float64]":
        """
        Adjacency matrix.

        Parameters
        ----------
        format : {"sparse", "coo", "dense"}, default "sparse"
            ``"sparse"`` returns a SciPy CSR matrix.
            ``"coo"`` returns a SciPy COO matrix.
            ``"dense"`` returns a NumPy array; **refused** for n > 50 000
            nodes (would require ≥ 20 GB RAM).

        Returns
        -------
        A : csr_matrix | coo_matrix | ndarray
            Step counts from row to column, shape (n_nodes, n_nodes).
        """
        self._ensure_built()
        return self._graph.adjacency_matrix(format=format)

    def edges_coo(
        self,
    ) -> "tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]":
        """
        Edge list in COO (coordinate) format.

        Returns
        -------
        rows : NDArray[int64]  — source node indices
        cols : NDArray[int64]  — target node indices
        weights : NDArray[float64] or None — edge weights (None if unweighted)
        """
        self._ensure_built()
        return self._graph.edges_coo()

    def as_networkx(self, force: bool = False) -> nx.Graph:
        """
        Convert to a NetworkX graph.

        Parameters
        ----------
        force : bool, default False
            If False, raises for n > 200 000 nodes to prevent accidental
            allocation of very large objects.

        Returns
        -------
        G : nx.DiGraph
            Nodes are the symbolic states from ``states``. Edge weights are
            transition counts.
        """
        self._ensure_built()
        graph = self._graph.as_networkx(force=force)
        return nx.relabel_nodes(graph, dict(enumerate(self.states)), copy=True)


# Factory function
def build_network(x: NDArray[np.float64], method: str, **kwargs):
    """
    Build network from time series (factory pattern).
    
    Parameters
    ----------
    x : array
        Time series
    method : str
        'hvg', 'nvg', 'recurrence', 'transition'
    **kwargs
        Method-specific parameters
    
    Returns
    -------
    graph : Graph-like object
        Built network with .edges, .degree_sequence(), etc.
    
    Examples
    --------
    >>> x = np.random.randn(1000)
    >>> hvg = build_network(x, 'hvg')
    >>> rn = build_network(x, 'recurrence', m=3, rule='knn', k=5)
    """
    builders = {
        'hvg': HVG,
        'nvg': NVG,
        'recurrence': RecurrenceNetwork,
        'transition': TransitionNetwork,
    }

    method = method.lower()
    if method not in builders:
        raise ValueError(f"Unknown method: {method}. Choose from {list(builders.keys())}")

    builder_cls = builders[method]
    builder = builder_cls(**kwargs)
    return builder.build(x)

