"""TransitionNetwork does what its arguments say."""

from __future__ import annotations

from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from ts2net import HVG, RecurrenceNetwork, TransitionNetwork, build_windows
from ts2net.config import TransitionConfig
from ts2net.core.graph import Graph
from ts2net.core.transition import TransitionNetwork as PartitionNetwork
from ts2net.core.transition import ordinal_patterns
from ts2net.factory import create_graph_builder
from ts2net.viz.graph import build_ordinal_partition_graph


@pytest.fixture
def series():
    return np.random.default_rng(0).standard_normal(200)


def test_output_modes_agree(series):
    """Degrees were all zero in both reduced modes."""
    full = TransitionNetwork(order=3).build(series)
    assert full.degree_sequence().sum() == full.n_edges > 0
    for output in ("degrees", "stats"):
        part = TransitionNetwork(order=3, output=output).build(series)
        assert (part.n_nodes, part.n_edges) == (full.n_nodes, full.n_edges)
        np.testing.assert_array_equal(part.degree_sequence(), full.degree_sequence())
        assert part.stats() == full.stats()


@pytest.mark.parametrize("builder", [HVG, RecurrenceNetwork])
def test_degrees_mode_knows_its_edge_count(series, builder):
    full = builder().build(series)
    assert builder(output="degrees").build(series).n_edges == full.n_edges


def test_patterns_match_the_definition_with_delay_and_ties():
    x = np.random.default_rng(1).integers(0, 3, 80).astype(float)
    for order, delay in [(3, 1), (3, 4), (4, 2)]:
        seen, expected = {}, []
        for i in range(len(x) - (order - 1) * delay):
            picks = [x[i + d * delay] for d in range(order)]
            rank = tuple(sorted(range(order), key=lambda d: (picks[d], d)))
            expected.append(seen.setdefault(rank, len(seen)))
        assert ordinal_patterns(x, order, delay).tolist() == expected


def test_delay_changes_the_network(series):
    a, b = (TransitionNetwork(delay=d).build(series).edges for d in (1, 5))
    assert a != b


@pytest.mark.parametrize("symbolizer", ["ordinal", "equal_width", "equal_freq"])
def test_factory_builds_every_symbolizer(series, symbolizer):
    config = TransitionConfig(symbolizer=symbolizer, n_states=4, order=1)
    if symbolizer == "ordinal":
        config = TransitionConfig()
    built = create_graph_builder("transition", config).build(series)
    assert built.n_edges > 0
    stats = build_windows(
        series, 100, 100, method="transition", symbolizer=symbolizer, output="edges"
    )
    assert (stats["n_edges"] > 0).all()


def test_symbolizers_differ_on_skewed_data(series):
    skewed = np.exp(3 * series)
    a, b = (
        TransitionNetwork(symbolizer=s, order=1).build(skewed).n_edges
        for s in ("equal_width", "equal_freq")
    )
    assert a < b


@pytest.mark.parametrize("bad", [{"symbolizer": "kmeans"}, {"delay": 0}])
def test_unsupported_arguments_are_errors(series, bad):
    with pytest.raises(ValueError):
        TransitionNetwork(**bad).build(series)


def test_nodes_are_patterns_and_weights_are_counts(series):
    """Order was used twice, so order 3 gave 54 nodes for 6 patterns."""
    tn = TransitionNetwork(order=3).build(series)
    assert (tn.n_nodes, tn.n_edges) == (6, 18)
    assert sorted(tn.states) == sorted(permutations(range(3)))
    path = [tuple(np.argsort(series[i : i + 3]).tolist()) for i in range(198)]
    expected = Counter(zip(path[:-1], path[1:], strict=True))
    found = {(tn.states[i], tn.states[j]): w for i, j, w in tn.edges}
    assert found == expected
    dense = tn.adjacency_matrix(format="dense")
    assert dense.shape == (6, 6) and dense.sum() == 197
    graph = tn.as_networkx()
    assert graph.number_of_nodes() == 6
    assert set(graph.nodes) == set(tn.states)
    assert not any(isinstance(node, (int, np.integer)) for node in graph.nodes)
    assert graph.number_of_edges() == tn.n_edges
    assert all("weight" in data for *_, data in graph.edges(data=True))


def test_as_networkx_keeps_pattern_nodes_and_weights():
    """Issue 1: integer IDs must not sit beside the symbolic nodes."""
    x = np.array([0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.9])
    tn = TransitionNetwork(symbolizer="ordinal", order=2).build(x)
    graph = tn.as_networkx()
    assert tn.states == [(1, 0), (0, 1)]
    assert set(graph.nodes) == {(1, 0), (0, 1)}
    assert graph.number_of_nodes() == tn.n_nodes == 2
    assert graph[(1, 0)][(0, 1)]["weight"] == 3
    assert graph[(0, 1)][(1, 0)]["weight"] == 2
    fitted = TransitionNetwork(symbolizer="ordinal", order=2).fit_transform(x)
    assert set(fitted.nodes) == set(graph.nodes)
    assert fitted[(1, 0)][(0, 1)]["weight"] == 3


def test_labeled_edges_do_not_gain_integer_isolates():
    graph = Graph(
        edges=[((1, 0), (0, 1), 3.0), ((0, 1), (1, 0), 2.0)],
        n_nodes=2,
        directed=True,
        weighted=True,
    ).as_networkx()
    assert set(graph.nodes) == {(1, 0), (0, 1)}
    assert graph.number_of_nodes() == 2


def test_memory_chains_symbols(series):
    chained = TransitionNetwork(order=3, memory=3).build(series)
    assert chained.n_nodes == len(set(ordinal_blocks(series, 3, 3)))
    assert all(len(state) == 3 and len(state[0]) == 3 for state in chained.states)
    bins = TransitionNetwork("equal_freq", order=2, bins=4).build(series)
    assert bins.n_nodes == 16
    single = TransitionNetwork("equal_freq", memory=1, bins=4).build(series)
    assert len(single.states) == 4
    with pytest.raises(ValueError):
        TransitionNetwork(memory=0).build(series)


def ordinal_blocks(x, order, memory):
    labels = ordinal_patterns(x, order).tolist()
    return [tuple(labels[i : i + memory]) for i in range(len(labels) - memory + 1)]


def test_entropy_rate_of_noise_is_known():
    """A fourth independent value makes the three next patterns 1/4, 1/4, 1/2 likely."""
    x = np.random.default_rng(5).normal(size=50_000)
    tn = PartitionNetwork(symbolizer="ordinal", order=3, partition_mode=True)
    tn.fit_transform(x)
    assert tn.entropy_rate() == pytest.approx(1.5, abs=0.005)


def test_same_network_as_the_plot(series):
    drawn = build_ordinal_partition_graph(series, embed_dim=3)
    built = TransitionNetwork(order=3).build(series)
    assert (drawn.graph.number_of_nodes(), drawn.graph.number_of_edges()) == (
        built.n_nodes,
        built.n_edges,
    )
