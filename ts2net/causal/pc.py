"""The PC algorithm, for independent samples of variables without hidden causes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from .ci_tests import partial_correlation_ci_test

Independence = Callable[[int, int, tuple[int, ...]], bool]
SepSets = dict[frozenset[int], frozenset[int]]


@dataclass
class PCResult:
    """
    Outcome of :func:`pc_algorithm`.

    Attributes
    ----------
    cpdag : networkx.DiGraph
        A link that could be oriented is one edge with ``edge_type="directed"``.
        One that could not is a pair of edges with ``edge_type="undirected"``,
        since both directions fit the data equally well.
    skeleton : networkx.Graph
        The links without direction.
    separating_sets : dict
        For each pair without a link, the variables that made it independent.
    """

    cpdag: nx.DiGraph
    skeleton: nx.Graph
    separating_sets: SepSets
    variable_names: list[str]
    alpha: float
    n_obs: int

    def directed_edges(self) -> list[tuple[int, int]]:
        """Links whose direction the data settle, as ``(cause, effect)``."""
        return [
            (u, v)
            for u, v, kind in self.cpdag.edges(data="edge_type")
            if kind == "directed"
        ]


def _check(
    data: Any, names: Sequence[str] | None
) -> tuple[NDArray[np.float64], list[str]]:
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            f"data must be (n_samples, n_variables >= 2), got shape {data.shape}"
        )
    if len(data) < 10:
        raise ValueError(f"at least 10 samples are needed, got {len(data)}")
    if not np.isfinite(data).all():
        raise ValueError("data contains NaN or infinity")
    labels = (
        list(names) if names is not None else [f"X{i}" for i in range(data.shape[1])]
    )
    if len(labels) != data.shape[1]:
        raise ValueError(f"{len(labels)} variable_names for {data.shape[1]} variables")
    return data, labels


def _tester(data: NDArray[np.float64], alpha: float) -> Independence:
    def independent(x: int, y: int, cond: tuple[int, ...]) -> bool:
        return partial_correlation_ci_test(data, x, y, cond, alpha)[0]

    return independent


def _learn_skeleton(
    n_vars: int, independent: Independence, largest: int
) -> tuple[nx.Graph, SepSets]:
    """
    Remove every link that some set of neighbours explains.

    Neighbours are fixed while one size of set is being tried, so the result
    does not depend on the order of the variables (Colombo and Maathuis 2014).
    """
    graph = nx.complete_graph(n_vars)
    separators: SepSets = {}
    for size in range(largest + 1):
        near = {v: set(graph[v]) for v in graph}
        if all(len(s) - 1 < size for s in near.values()):
            break
        for x, y in sorted(graph.edges):
            tried = set()
            for side in (near[x] - {y}, near[y] - {x}):
                for cond in combinations(sorted(side), size):
                    if cond in tried:
                        continue
                    tried.add(cond)
                    if independent(x, y, cond):
                        graph.remove_edge(x, y)
                        separators[frozenset((x, y))] = frozenset(cond)
                        break
                if not graph.has_edge(x, y):
                    break
    return graph, separators


def _unshielded(graph: nx.Graph) -> list[tuple[int, int, int]]:
    """Triples ``a - b - c`` with ``a`` and ``c`` not linked."""
    return [
        (a, b, c)
        for b in sorted(graph)
        for a, c in combinations(sorted(graph[b]), 2)
        if not graph.has_edge(a, c)
    ]


def _orient(graph: nx.Graph, separators: SepSets) -> nx.DiGraph:
    """Orient colliders, then everything that follows from them (Meek 1995)."""
    arrows = {
        arrow
        for a, b, c in _unshielded(graph)
        if b not in separators.get(frozenset((a, c)), frozenset())
        for arrow in ((a, b), (c, b))
    }
    # Sampling error can ask for both directions. Then neither is known.
    directed = {(u, v) for u, v in arrows if (v, u) not in arrows}
    open_links = {
        pair
        for u, v in graph.edges
        for pair in ((u, v), (v, u))
        if (u, v) not in directed and (v, u) not in directed
    }

    def follows(b: int, c: int) -> bool:
        """Must the open link ``b - c`` be ``b -> c``?"""
        into_b = [a for a in graph[b] if (a, b) in directed]
        into_c = [a for a in graph[c] if (a, c) in directed]
        return (
            # Otherwise a -> b <- c would be a collider that was not found.
            any(a != c and not graph.has_edge(a, c) for a in into_b)
            # Otherwise b -> a -> c -> b would be a cycle.
            or any((b, a) in directed for a in into_c)
            # Otherwise two such cycles could only be avoided by a new collider.
            or any(
                (b, a) in open_links
                and (b, d) in open_links
                and not graph.has_edge(a, d)
                for a, d in combinations(into_c, 2)
            )
        )

    while True:
        found = next(((b, c) for b, c in sorted(open_links) if follows(b, c)), None)
        if found is None:
            break
        directed.add(found)
        open_links -= {found, found[::-1]}

    out = nx.DiGraph()
    out.add_nodes_from(graph)
    out.add_edges_from(directed, edge_type="directed")
    out.add_edges_from(open_links, edge_type="undirected")
    return out


def pc_algorithm(
    data: Any,
    alpha: float = 0.05,
    variable_names: Sequence[str] | None = None,
    max_conditioning_set: int | None = None,
) -> PCResult:
    """
    Causal structure of variables from independent samples (Spirtes et al. 2000).

    Parameters
    ----------
    data : array (n_samples, n_variables)
        Independent rows. For time series use :func:`ts2net.causal.pcmci`, since
        autocorrelation makes these tests reject far too often.
    alpha : float, default 0.05
        Level of each independence test. Smaller values give sparser graphs.
    variable_names : list of str, optional
    max_conditioning_set : int, optional
        Largest number of variables to condition on. No limit by default.

    Notes
    -----
    The result is right in the limit of many samples if every common cause of
    two variables was measured, no cause cancels another exactly, there are no
    feedback loops, and dependence is linear. Use :func:`fci_algorithm` if common
    causes may be missing.

    References
    ----------
    Spirtes, P., Glymour, C., & Scheines, R. (2000). *Causation, Prediction, and
    Search* (2nd ed.). MIT Press.

    Colombo, D., & Maathuis, M. H. (2014). *JMLR*, 15, 3921-3962.

    Meek, C. (1995). *Proc. UAI*, 403-410.

    Examples
    --------
    >>> import numpy as np
    >>> from ts2net.causal import pc_algorithm
    >>> rng = np.random.default_rng(0)
    >>> a, b = rng.standard_normal((2, 1000))
    >>> c = a + b + rng.standard_normal(1000)
    >>> sorted(pc_algorithm(np.column_stack([a, b, c]), alpha=0.01).directed_edges())
    [(0, 2), (1, 2)]
    """
    data, names = _check(data, variable_names)
    n_vars = data.shape[1]
    largest = n_vars - 2 if max_conditioning_set is None else max_conditioning_set
    skeleton, separators = _learn_skeleton(n_vars, _tester(data, alpha), largest)
    cpdag = _orient(skeleton, separators)
    for graph in (skeleton, cpdag):
        nx.set_node_attributes(graph, dict(enumerate(names)), "name")
    return PCResult(cpdag, skeleton, separators, names, alpha, len(data))
