from __future__ import annotations
import numpy as np
import networkx as nx
from typing import Dict, Literal, Optional, Tuple

from ._standardize import standardize

try:
    import igraph as ig
    import leidenalg as la
except Exception:
    ig = None
    la = None


def _nx_to_igraph(G: nx.Graph) -> ig.Graph:
    if ig is None:
        raise RuntimeError("Install python-igraph and leidenalg.")
    mapping = {n: i for i, n in enumerate(G.nodes())}
    H = ig.Graph()
    H.add_vertices(len(mapping))
    edges = [(mapping[u], mapping[v]) for u, v in G.edges()]
    H.add_edges(edges)
    return H, mapping


def _community_labels_from_sets(comms) -> Dict:
    """Convert community sets to node->community_id mapping."""
    return {u: cid for cid, C in enumerate(comms) for u in C}


def _leiden_sets(
    graph: nx.Graph, weight: str | None, resolution: float, seed: int | None
) -> list[set]:
    if ig is None or la is None:
        raise ImportError("The leiden method needs python-igraph and leidenalg")
    converted, mapping = _nx_to_igraph(graph)
    if weight is not None:
        converted.es["w"] = [d.get(weight, 1.0) for _, _, d in graph.edges(data=True)]
    part = la.find_partition(
        converted,
        la.RBConfigurationVertexPartition,
        weights="w" if weight is not None else None,
        resolution_parameter=resolution,
        seed=seed,
    )
    nodes = list(mapping)
    return [{nodes[i] for i in members} for members in part]


def detect_communities(
    G: nx.Graph,
    method: Literal["louvain", "leiden", "label_propagation", "greedy"] = "louvain",
    weight: Optional[str] = "weight",
    seed: Optional[int] = 3363,
) -> Dict:
    """
    Community of each node.

    A weight is read as the strength of a tie. Networks from
    :func:`ts2net.multivariate.net_knn` and its relatives carry distances instead,
    and say so, in which case ``exp(-distance / mean distance)`` is used.
    """
    H = G.to_undirected()
    if weight is not None and G.graph.get("weight") == "distance":
        gaps = nx.get_edge_attributes(H, weight)
        scale = float(np.mean(list(gaps.values()))) if gaps else 0.0
        ties = {e: np.exp(-gap / scale) if scale else 1.0 for e, gap in gaps.items()}
        nx.set_edge_attributes(H, ties, weight)

    def _louvain():
        comms = nx.algorithms.community.louvain_communities(H, weight=weight, seed=seed)
        return _community_labels_from_sets(comms)
    
    def _label_propagation():
        comms = nx.algorithms.community.asyn_lpa_communities(H, weight=weight, seed=seed)
        return _community_labels_from_sets(comms)
    
    def _greedy():
        comms = nx.algorithms.community.greedy_modularity_communities(H, weight=weight)
        return _community_labels_from_sets(comms)
    
    def _leiden():
        return _community_labels_from_sets(_leiden_sets(H, weight, 1.0, seed))

    method_handlers = {
        "louvain": _louvain,
        "label_propagation": _label_propagation,
        "greedy": _greedy,
        "leiden": _leiden,
    }
    
    handler = method_handlers.get(method)
    if handler is None:
        raise ValueError(f"Unknown method: {method}")
    
    return handler()


def _role_features_basic(G: nx.Graph) -> tuple[list, np.ndarray]:
    """Seven raw structural features per node, in node order.

    Returns ``(nodes, X)`` with X **unstandardized**. Standardization is owned
    by :mod:`ts2net.networks._standardize`; callers apply it exactly once to
    the final matrix they assemble. Returning raw columns is what allows
    `role_features_extended` to concatenate these with its own features and
    standardize the result a single time.

    Columns: degree, clustering, PageRank, eigenvector centrality, k-core
    number, betweenness, closeness.
    """
    H = G.to_undirected()
    # PageRank reads a weight as a tie, which a distance is not.
    tie = None if G.graph.get("weight") == "distance" else "weight"
    nodes = list(H.nodes())
    deg = np.array([H.degree(n) for n in nodes], float)
    cc = np.array(list(nx.clustering(H).values()), float)
    pr = np.array(list(nx.pagerank(H, weight=tie).values()), float)
    try:
        ev = nx.eigenvector_centrality_numpy(H)
        ev = np.array([ev[n] for n in nodes], float)
    except Exception:
        ev = np.zeros_like(deg)
    core = nx.core_number(H)
    core = np.array([core[n] for n in nodes], float)
    btw = np.array(list(nx.betweenness_centrality(H, normalized=True).values()), float)
    clo = np.array(list(nx.closeness_centrality(H).values()), float)
    X = np.vstack([deg, cc, pr, ev, core, btw, clo]).T
    return nodes, X


def node_roles(
    G: nx.Graph,
    n_roles: int = 4,
    features: Literal["basic"] = "basic",
    n_init: int = 10,
    seed: int = 3363,
) -> Tuple[Dict, np.ndarray]:
    from sklearn.cluster import KMeans

    if features != "basic":
        raise ValueError("Only 'basic' features supported.")
    nodes, X = _role_features_basic(G)
    X = standardize(X)
    km = KMeans(n_clusters=int(n_roles), n_init=n_init, random_state=seed)
    lab = km.fit_predict(X)
    assign = {n: int(c) for n, c in zip(nodes, lab)}
    return assign, km.cluster_centers_
