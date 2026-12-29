from __future__ import annotations
import numpy as np
import networkx as nx
from typing import Sequence, Callable, Optional, Tuple


def net_kout(
    D: np.ndarray,
    k: int,
    names: Optional[Sequence[str]] = None,
    weight_fn: Optional[Callable[[float], float]] = None,
) -> Tuple[nx.DiGraph, np.ndarray]:
    n = D.shape[0]
    if k < 1 or k >= n:
        raise ValueError(f"k must be in range [1, {n - 1}], got {k}")
    apart = np.array(D, dtype=float)
    np.fill_diagonal(apart, np.inf)
    idx = np.argsort(apart, axis=1, kind="stable")[:, :k]
    A = np.zeros((n, n), float)
    for i in range(n):
        for j in idx[i]:
            w = 1.0 if weight_fn is None else float(weight_fn(float(D[i, j])))
            A[i, j] = w
    G = nx.from_numpy_array(A, create_using=nx.DiGraph)
    if names is not None:
        G = nx.relabel_nodes(G, {i: names[i] for i in range(n)})
    return G, A
