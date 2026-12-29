"""Distances, networks, motifs and events checked where the answer is known."""

from itertools import permutations, product

import networkx as nx
import numpy as np
import pytest

from ts2net.core import motif_summary
from ts2net.distances.core import correlation_distance
from ts2net.distances.core import tsdist_ccf as ccf_matrix
from ts2net.distances.core import tsdist_vr as spike_distance
from ts2net.distances.dtw import _dtw_python, cdist_dtw, dtw_distance
from ts2net.events import events_from_ts, tssim_event_sync
from ts2net.graphs.distances_extra import (
    _soft_dtw,
    matrix_profile_distance_matrix,
    soft_dtw_distance,
)
from ts2net.graphs.similarity import similarity_network
from ts2net.graphs.transition import sax_symbolize
from ts2net.multivariate.builders import net_enn, net_knn, net_knn_approx, net_weighted
from ts2net.multivariate.distances import (
    ts_dist,
    tsdist_dtw,
    tsdist_es,
    tsdist_vr,
)
from ts2net.multivariate.joint_cross import (
    cross_visibility_graph,
    joint_recurrence_network,
    network_comparison_metrics,
)
from ts2net.networks.builders import net_kout
from ts2net.networks.motifs import directed_3node_motifs, undirected_4node_motifs
from ts2net.scale import approximate_knn_network
from ts2net.stats import permutation_entropy


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def paths(n, m):
    """Every warping path between series of length n and m."""
    if (n, m) == (1, 1):
        return [[(0, 0)]]
    steps = [(n - 1, m), (n, m - 1), (n - 1, m - 1)]
    return [
        path + [(n - 1, m - 1)]
        for a, b in steps
        if a > 0 and b > 0
        for path in paths(a, b)
    ]


def test_every_dtw_is_the_least_cost_over_all_paths(rng):
    panel = rng.normal(size=(3, 6))
    for i, j in product(range(3), range(3)):
        costs = [
            sum((panel[i, a] - panel[j, b]) ** 2 for a, b in p) for p in paths(6, 6)
        ]
        best = np.sqrt(min(costs))
        assert dtw_distance(panel[i], panel[j]) == pytest.approx(best)
        assert _dtw_python(panel[i], panel[j]) == pytest.approx(best)
        assert tsdist_dtw(panel[i], panel[j], normalize=False) == pytest.approx(best)
        assert ts_dist(panel, "dtw", normalize=False)[i, j] == pytest.approx(best)
        assert tsdist_dtw(panel[i], panel[j]) == pytest.approx(
            ts_dist(panel, "dtw")[i, j]
        )


@pytest.mark.parametrize("band", [None, 0, 2])
def test_dtw_backends_agree_on_the_band(rng, band):
    panel = rng.normal(size=(5, 25))
    dist = cdist_dtw(panel, band=band, backend="python")
    np.testing.assert_allclose(cdist_dtw(panel, band=band), dist)
    if band == 0:
        assert dist[0, 1] == pytest.approx(np.linalg.norm(panel[0] - panel[1]))


def test_soft_dtw_sums_over_paths_and_diverges_from_zero(rng):
    x, y = rng.normal(size=(2, 5))
    costs = np.array([sum((x[a] - y[b]) ** 2 for a, b in p) for p in paths(5, 5)])
    assert _soft_dtw(x, y, 0.7) == pytest.approx(
        -0.7 * np.log(np.exp(-costs / 0.7).sum())
    )
    assert soft_dtw_distance(x, x) == 0
    # Clipping at zero used to call these two equal.
    assert soft_dtw_distance(x, x + 0.1) > 0
    assert soft_dtw_distance(x, y, 1e-4) == pytest.approx(
        dtw_distance(x, y) ** 2, abs=1e-2
    )


def test_event_distance_is_symmetric_and_free_of_units(rng):
    x, y = rng.normal(size=(2, 200))
    assert tsdist_es(x, y) == tsdist_es(y, x)
    assert tsdist_es(x, 1000 + 5 * x) == 0
    a, b = np.zeros(50), np.zeros(50)
    a[[5, 20, 40]] = b[[6]] = 1
    assert tsdist_es(a, b, threshold=0.5) == pytest.approx(1 - 2 / 4)


def test_van_rossum_for_one_extra_spike():
    # matrix lone spike is at distance 1 from none, whatever tau.
    for tau in (0.5, 3.0):
        assert spike_distance([1.0, 40.0], [1.0], tau) == pytest.approx(1, abs=1e-3)
    t = np.linspace(0, 12, 200_001)
    gap = np.exp(-np.maximum(t - 1, 0) / 3) * (t >= 1)
    gap -= np.exp(-np.maximum(t - 4, 0) / 3) * (t >= 4)
    area = (gap**2).sum() * (t[1] - t[0])
    assert spike_distance([1.0], [4.0], 3.0, T=12) == pytest.approx(
        np.sqrt(area / 1.5), abs=1e-3
    )
    a, b = np.zeros(60), np.zeros(60)
    a[10] = b[30] = 1
    trace = np.exp(-np.arange(50) / 2.0)
    other = np.r_[np.zeros(20), trace[:30]]
    size = np.sqrt((trace**2).sum() + (other**2).sum())
    expected = np.linalg.norm(trace - other) / size
    assert tsdist_vr(a, b, tau=2.0, threshold=0.5) == pytest.approx(expected)


def test_correlation_distances_of_a_rescaled_series(rng):
    for x in rng.normal(size=(20, 40)):
        assert ccf_matrix(np.vstack([x, 3 * x + 2]))[0, 1] == pytest.approx(0, abs=1e-7)
        for method in ("pearson", "spearman", "kendall"):
            assert correlation_distance(x, 3 * x + 2, method) == pytest.approx(
                0, abs=1e-7
            )


def test_matrix_profile_distances_are_symmetric(rng):
    panel = rng.normal(size=(3, 40)).cumsum(axis=1)
    np.testing.assert_allclose(
        matrix_profile_distance_matrix(panel),
        matrix_profile_distance_matrix(panel[::-1])[::-1, ::-1],
    )


def test_identical_series_are_linked():
    dist = np.array([[0.0, 0, 5], [0, 0, 5], [5, 5, 0]])
    assert net_knn(dist, 1, weighted=True)[0].has_edge(0, 1)
    assert list(net_enn(dist, epsilon=1, weighted=True)[0].edges(data="weight")) == [
        (0, 1, 0)
    ]
    assert net_weighted(dist)[0].number_of_edges() == 3
    assert list(net_weighted(dist, threshold=1)[0].edges) == [(0, 1)]
    _, matrix = net_kout(np.zeros((12, 12)), 3)
    assert not np.diag(matrix).any() and (matrix.sum(axis=1) == 3).all()


def test_mutual_neighbours_keep_their_distance():
    dist = np.array([[0.0, 2, 3], [2, 0, 3], [3, 3, 0]])
    graph, matrix = net_knn(dist, 1, mutual=True, weighted=True, directed=True)
    assert sorted(graph.edges(data="weight")) == [(0, 1, 2), (1, 0, 2)]
    assert matrix[0, 1] == matrix[1, 0] == 2


def test_neighbour_networks_agree_at_any_size(rng):
    """The builder used from 500 series up lost edges."""
    panel = rng.normal(size=(60, 30))
    dist = ts_dist(panel, "correlation")
    graph, _ = net_knn(dist, 4, weighted=True)
    wanted = {(i, j) for i in range(60) for j in np.argsort(dist[i])[1:5]}
    assert set(map(frozenset, graph.edges)) == set(map(frozenset, wanted))
    for other in (
        approximate_knn_network(dist, 4)[0],
        net_knn_approx(dist, 4)[0],
        similarity_network(panel, k=4, approx_threshold=10)[0],
    ):
        assert set(map(frozenset, other.edges)) == set(map(frozenset, graph.edges))


@pytest.mark.parametrize("rule", ["knn", "epsilon", "threshold", "complete"])
def test_every_similarity_rule_runs(rng, rule):
    panel = rng.normal(size=(8, 50))
    graph, dist = similarity_network(panel, rule=rule, k=2, epsilon=0.9, threshold=0.9)
    if rule in ("epsilon", "threshold"):
        assert graph.number_of_edges() == (dist[np.triu_indices(8, 1)] < 0.9).sum()


def test_triad_types_do_not_depend_on_node_order():
    graph = nx.DiGraph([(0, 1), (1, 2)])
    codes = {
        next(iter(directed_3node_motifs(nx.relabel_nodes(graph, dict(enumerate(p))))))
        for p in permutations("abc")
    }
    assert len(codes) == 1
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    found = set()
    for bits in product([0, 1], repeat=6):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(3))
        graph.add_edges_from(p for p, b in zip(pairs, bits, strict=True) if b)
        found |= set(directed_3node_motifs(graph))
    assert len(found) == 13  # connected triads on three nodes


@pytest.mark.parametrize(
    "name, graph",
    [
        ("4-clique", nx.complete_graph(4)),
        ("diamond", nx.Graph([(0, 1), (1, 2), (2, 0), (1, 3), (2, 3)])),
        ("square", nx.cycle_graph(4)),
        ("triangle-tail", nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])),
        ("4-chain", nx.path_graph(4)),
        ("4-star", nx.star_graph(3)),
    ],
)
def test_four_node_shapes(name, graph):
    found = {k: v["count"] for k, v in undirected_4node_motifs(graph).items()}
    assert found.pop(name) == 1 and not any(found.values())
    apart = nx.Graph([(0, 1), (1, 2), (2, 0)])
    apart.add_node(3)
    assert not any(v["count"] for v in undirected_4node_motifs(apart).values())


def test_open_triples_are_counted_once():
    graph = nx.Graph(
        [(0, 1), (1, 2), (2, 0), (2, 3)]
    )  # one triangle, two open, one other
    assert motif_summary(graph)["other_3_node"] == 1


def test_event_synchronization_of_a_train_with_itself(rng):
    train = np.sort(rng.choice(1000, 40, replace=False))
    assert tssim_event_sync(train, train) == (0.5, 0.5, pytest.approx(1.0))
    x = rng.normal(size=300)
    np.testing.assert_array_equal(
        events_from_ts(x, "peaks"), events_from_ts(1000 * x + 7, "peaks")
    )
    ramp = np.r_[np.zeros(3), np.ones(7)]
    assert events_from_ts(ramp, thresh=0.5, min_separation=3).tolist() == [3, 6, 9]


def test_joint_recurrence_keeps_both_directions(rng):
    x = rng.normal(size=40)
    graph, matrix = joint_recurrence_network(x, x, k=3, method="knn", directed=True)
    assert (matrix.sum(axis=1) == 3).all() and graph.number_of_edges() == 120


def test_cross_visibility_runs_on_joined_time(rng):
    a, b = rng.normal(size=(2, 30))
    graph, _ = cross_visibility_graph(
        a, b, method="nvg", weight_mode="time_gap", limit=6
    )
    assert graph.number_of_edges() > 0
    assert all(w == j - i <= 6 for i, j, w in graph.edges(data="weight"))


def test_network_comparison_sees_density_and_ignores_edge_direction():
    a, b = nx.Graph([(0, 1), (1, 2)]), nx.Graph([(1, 0), (2, 1)])
    c = nx.complete_graph(3)
    found = network_comparison_metrics([a, b, c])
    assert found["edge_overlap"][0, 1] == 1
    assert found["density_similarity"][0, 2] == pytest.approx(2 / 3)


def test_permutation_entropy_uses_every_sample(rng):
    x = np.tile([0.0, 1.0], 50)
    assert permutation_entropy(x, 2) == pytest.approx(1, abs=1e-3)
    assert permutation_entropy(x, 2, delay=2) == 0  # each pair is equal
    y = rng.normal(size=30_000)
    assert permutation_entropy(y, 3, delay=4) == pytest.approx(1, abs=1e-3)


def test_sax_symbols_are_equally_likely_for_gaussian_data(rng):
    symbols = sax_symbolize(rng.normal(size=60_000), n_bins=8, word_size=1)
    np.testing.assert_allclose(
        np.bincount(symbols, minlength=8) / 60_000, 1 / 8, atol=0.01
    )
    assert (np.diff(sax_symbolize(np.arange(80.0), n_bins=4, word_size=2)) >= 0).all()
