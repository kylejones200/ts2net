"""Counts of the shapes that connected groups of three or four nodes take."""

import networkx as nx

_NAMES = {
    "K4": "4-clique",
    "other": "diamond",
    "C4": "square",
    "triangle_tail": "triangle-tail",
    "P4": "4-chain",
    "K1,3": "4-star",
}


def directed_3node_motifs(G: nx.DiGraph) -> dict:
    """
    Connected triads of a directed graph, by type.

    Keys are links 01 02 10 12 20 21 as bits, for the node order that gives the
    largest code, so each of the 13 types has one key.
    """
    from ..core import directed_3node_motifs as count

    return count(G)


def undirected_4node_motifs(G: nx.Graph) -> dict:
    """Connected groups of four nodes by shape. The six shapes are exhaustive."""
    from ..core import undirected_4node_motifs as count

    found = count(G)
    none = {"count": 0, "freq": 0}
    return {name: found.get(key, none) for key, name in _NAMES.items()}
