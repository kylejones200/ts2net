"""TransitionNetwork does what its arguments say."""

from __future__ import annotations

import numpy as np
import pytest

from ts2net import HVG, RecurrenceNetwork, TransitionNetwork, build_windows
from ts2net.config import TransitionConfig
from ts2net.core.transition import ordinal_patterns
from ts2net.factory import create_graph_builder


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
