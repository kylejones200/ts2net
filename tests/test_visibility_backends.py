"""The visibility backends against the definition, and against each other.

Series here are small integers over a small range. That is what a quantized
sensor or a smart meter produces, it puts a tie or a collinear run in nearly
every window, and it keeps slope comparisons exact in floating point.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from ts2net import HVG, NVG, build_windows
from ts2net.core.visibility.edges import visibility_edges
from ts2net.core.visibility.weights import compute_weight, edge_weights
from ts2net.core.visibility_backend import visibility_degree_stats
from ts2net.scale.incremental import IncrementalHVG

ts2net_rs = pytest.importorskip("ts2net_rs")


def by_definition(x, kind, limit=None):
    """Edges straight from the published inequality."""
    n = len(x)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if limit is not None and j - i > limit:
                continue
            k = np.arange(i + 1, j)
            if kind == "hvg":
                clear = np.all(x[k] < min(x[i], x[j]))
            else:
                clear = np.all((x[k] - x[i]) * (j - i) < (x[j] - x[i]) * (k - i))
            if clear:
                out.append((i, j))
    return out


def tied_series():
    rng = np.random.default_rng(7)
    for levels in (1, 2, 3, 6):
        for n in (2, 3, 17, 80):
            yield rng.integers(0, levels, n).astype(float)


@pytest.mark.parametrize("backend", ["rust", "numba", "python"])
@pytest.mark.parametrize("kind", ["hvg", "nvg"])
@pytest.mark.parametrize("limit", [None, 1, 9])
def test_every_backend_matches_the_definition_on_ties(backend, kind, limit):
    for x in tied_series():
        edges, truncated = visibility_edges(x, kind, limit=limit, backend=backend)
        assert [tuple(e) for e in edges.tolist()] == by_definition(x, kind, limit)
        assert not truncated


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind,builder", [("hvg", HVG), ("nvg", NVG)])
def test_builders_windows_and_degree_stats_agree(kind, builder):
    """These took different code paths and gave different NVGs."""
    for x in tied_series():
        expected = by_definition(x, kind)
        built = builder().build(x)
        assert built.edges == expected
        assert built.n_edges == len(expected)
        assert visibility_degree_stats(x, kind)["n_edges"] == len(expected)
        windows = build_windows(x, len(x), method=kind, limit=len(x))
        assert windows["n_edges"].tolist() == [len(expected)]


def test_the_smallest_tie_that_used_to_be_wrong():
    # The middle 1 blocks: 1 < min(1, 2) is false.
    assert HVG().build(np.array([1.0, 1.0, 2.0])).edges == [(0, 1), (1, 2)]


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weighted", [False, "slope"])
def test_array_graph_matches_networkx(directed, weighted):
    x = np.random.default_rng(0).standard_normal(200)
    built = HVG(directed=directed, weighted=weighted).build(x)
    graph = built.as_networkx()
    assert isinstance(graph, nx.DiGraph) is directed
    weight = "weight" if weighted else None
    np.testing.assert_allclose(
        built.adjacency_matrix(format="dense"),
        nx.to_numpy_array(graph, nodelist=range(200), weight=weight),
    )
    degree = graph.out_degree() if directed else graph.degree()
    assert built.degree_sequence().tolist() == [d for _, d in degree]


@pytest.mark.parametrize("mode", ["absdiff", "time_gap", "slope", "min_clearance"])
def test_array_weights_match_the_scalar_form(mode):
    x = np.random.default_rng(1).standard_normal(300)
    edges, _ = visibility_edges(x, "nvg")
    expected = [compute_weight(x, i, j, mode) for i, j in edges.tolist()]
    np.testing.assert_array_equal(edge_weights(x, edges, mode), expected)


@pytest.mark.parametrize("limit", [None, 5])
def test_incremental_matches_batch_on_ties(limit):
    for x in tied_series():
        inc = IncrementalHVG.from_series(x, limit=limit)
        assert sorted(inc.to_graph().edges) == by_definition(x, "hvg", limit)


def test_incremental_append_does_not_rescan_the_series():
    # Quadratic work would take minutes here.
    x = np.random.default_rng(2).standard_normal(100_000)
    inc = IncrementalHVG.from_series(x)
    assert inc.n_edges == HVG().build(x).n_edges


def test_edge_budget_truncates_and_warns():
    x = np.random.default_rng(3).standard_normal(200)
    full = NVG().build(x)
    with pytest.warns(UserWarning, match="Hit edge limit"):
        part = NVG(max_edges=50).build(x)
    assert part.edges == full.edges[:50]


class TestTheExtensionNeverTakesPythonDown:
    """Each of these aborted the interpreter instead of raising or answering."""

    def test_neighbours_of_quantized_points(self):
        points = np.round(np.random.default_rng(4).random((500, 2)) * 2)
        idx, dist = ts2net_rs.knn(points, 3)
        gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        np.testing.assert_array_equal(dist, np.sort(gaps, axis=1)[:, :3])
        assert all(i not in row for i, row in enumerate(idx.tolist()))
        assert len(ts2net_rs.radius(points, 1.0)) == 500

    def test_recurrence_windows_over_a_quantized_signal(self):
        x = np.round(np.sin(np.arange(2000) / 20) * 2) / 2
        stats = build_windows(x, 256, 64, method="recurrence")
        assert np.all(stats["n_edges"] > 0)

    def test_column_major_input(self):
        rows = np.random.default_rng(5).random((4, 30))
        np.testing.assert_array_equal(
            ts2net_rs.cdist_dtw(np.asfortranarray(rows)), ts2net_rs.cdist_dtw(rows)
        )

    def test_reversed_view(self):
        events = np.arange(10, dtype=np.uint64)
        ts2net_rs.event_sync(events[::-1], events, True, None)

    @pytest.mark.parametrize("name", ["iaaft", "surrogate_phase"])
    def test_missing_values_are_an_error(self, name):
        args = (5, 1) if name == "iaaft" else (1,)
        with pytest.raises(ValueError, match="finite"):
            getattr(ts2net_rs, name)(np.array([1.0, np.nan, 2.0]), *args)

    def test_too_many_neighbours_is_an_error_not_padding(self):
        with pytest.raises(ValueError, match="below the number of points"):
            ts2net_rs.knn(np.zeros((3, 2)), 10)
