"""
Conversions from an edge array to NetworkX and SciPy.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy import sparse


def graph_and_matrix(
    x: NDArray[np.float64],
    edges: NDArray[np.int64],
    *,
    weighted: bool,
    directed: bool = False,
) -> tuple[nx.Graph, sparse.csr_matrix]:
    """NetworkX graph and CSR adjacency over the samples of ``x``.

    Weights, when asked for, are absolute differences in value. An undirected
    adjacency holds each edge in both triangles.
    """
    n = len(x)
    rows, cols = edges[:, 0], edges[:, 1]
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(range(n))
    if weighted:
        data = np.abs(x[rows] - x[cols]).astype(np.float64)
        graph.add_weighted_edges_from(
            zip(rows.tolist(), cols.tolist(), data.tolist(), strict=True)
        )
    else:
        data = np.ones(len(rows))
        graph.add_edges_from(edges.tolist())
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    return graph, matrix if directed else matrix + matrix.T
