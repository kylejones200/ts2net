"""
Temporal community tracking across graph windows.
"""

from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np


def community_labels(G: nx.Graph) -> dict[int, int]:
    """
    Assign community ids using connected components (fallback for sparse graphs).

    For denser graphs with networkx >= 2.8, uses greedy modularity communities
    when available.
    """
    if G.number_of_nodes() == 0:
        return {}

    try:
        from networkx.algorithms.community import greedy_modularity_communities

        if G.number_of_edges() > 0:
            comms = list(greedy_modularity_communities(G))
            labels: dict[int, int] = {}
            for cid, comm in enumerate(comms):
                for node in comm:
                    labels[node] = cid
            return labels
    except Exception:
        pass

    labels = {}
    for cid, component in enumerate(nx.connected_components(G)):
        for node in component:
            labels[node] = cid
    return labels


def partition_overlap(a: dict, b: dict) -> float:
    """Jaccard index of the node pairs that two partitions put together."""
    common = [node for node in a if node in b]
    if not common:
        return float("nan")

    def together(groups) -> int:
        return sum(size * (size - 1) // 2 for size in Counter(groups).values())

    both = together((a[node], b[node]) for node in common)
    first = together(a[node] for node in common)
    second = together(b[node] for node in common)
    either = first + second - both
    return both / either if either else 1.0


def track_communities(
    graphs: list[nx.Graph],
) -> dict[str, object]:
    """
    Track community structure across graph windows.

    Returns
    -------
    dict
        ``labels_per_window`` (list of node->community dicts),
        ``n_communities`` (array), ``stability`` (array). Stability is the
        share of node pairs together in both of two consecutive windows, among
        pairs together in either. It uses the nodes that both windows have and is
        NaN if there are none. Community numbers mean nothing across windows.
    """
    if not graphs:
        return {
            "labels_per_window": [],
            "n_communities": np.array([], dtype=np.int64),
            "stability": np.array([], dtype=np.float64),
        }

    labels_per_window = [community_labels(G) for G in graphs]
    n_communities = np.array(
        [len(set(lbls.values())) for lbls in labels_per_window],
        dtype=np.int64,
    )

    pairs = zip(labels_per_window[:-1], labels_per_window[1:], strict=True)
    stability = [partition_overlap(a, b) for a, b in pairs]

    return {
        "labels_per_window": labels_per_window,
        "n_communities": n_communities,
        "stability": np.asarray(stability, dtype=np.float64),
    }
