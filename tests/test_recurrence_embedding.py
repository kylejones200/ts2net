"""RecurrenceNetwork does what its arguments say, on every path to it."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from ts2net import RecurrenceNetwork, build_windows, reconstruct
from ts2net.core.recurrence import RecurrenceNetwork as CoreRecurrenceNetwork
from ts2net.core.recurrence_edges import phase_points, recurrence_edges
from ts2net.core.recurrence_optimized import (
    epsilon_recurrence_optimized,
    knn_recurrence_optimized,
    parallel_recurrence_batch,
)
from ts2net.graphs import adaptive_recurrence_network
from ts2net.sklearn import RollingNetworkFeatureExtractor

pytest.importorskip("ts2net_rs")

SCIPY = {"euclidean": "euclidean", "manhattan": "cityblock", "chebyshev": "chebyshev"}


@pytest.fixture(params=["continuous", "quantized"])
def series(request):
    x = np.random.default_rng(5).standard_normal(150)
    return x if request.param == "continuous" else np.round(x)


def by_definition(x, m, tau, metric, k=None, epsilon=None):
    n = len(x) - (m - 1) * tau
    states = np.array([[x[i + d * tau] for d in range(m)] for i in range(n)])
    gaps = cdist(states, states, SCIPY[metric])
    pairs = set()
    for i in range(n):
        others = [j for j in range(n) if j != i]
        if k is None:
            near = [j for j in others if gaps[i, j] <= epsilon]
        else:
            near = sorted(others, key=lambda j: (gaps[i, j], j))[:k]
        pairs |= {(min(i, j), max(i, j)) for j in near}
    return n, sorted(pairs)


@pytest.mark.parametrize("metric", sorted(SCIPY))
@pytest.mark.parametrize("m,tau", [(1, 1), (3, 1), (4, 6)])
@pytest.mark.parametrize("query", [{"k": 4}, {"epsilon": 1.0}])
def test_builder_matches_the_definition(series, m, tau, metric, query):
    rule = "knn" if "k" in query else "epsilon"
    n, expected = by_definition(series, m, tau, metric, **query)
    built = RecurrenceNetwork(m=m, tau=tau, rule=rule, metric=metric, **query)
    built.build(series)
    assert built.n_nodes == n
    assert built.edges == expected
    points = phase_points(series, m, tau)
    every_pair = recurrence_edges(
        points, rule=rule, metric=metric, backend="python", **query
    )
    assert [tuple(e) for e in every_pair.tolist()] == expected


def test_embedding_changes_the_network():
    """m and tau were accepted and ignored."""
    x = np.random.default_rng(0).standard_normal(300)
    networks = {
        tuple(RecurrenceNetwork(m=m, tau=tau).build(x).edges)
        for m, tau in [(None, 1), (3, 1), (3, 5)]
    }
    assert len(networks) == 3
    assert RecurrenceNetwork(m=1).build(x).edges == RecurrenceNetwork().build(x).edges


def test_agrees_with_the_reconstructed_state_space():
    x = np.sin(np.arange(400) / 9) + 0.1 * np.random.default_rng(1).random(400)
    state = reconstruct(x, dimension=3, delay=7)
    built = RecurrenceNetwork(m=3, tau=7, rule="epsilon", epsilon=0.3).build(x)
    np.testing.assert_array_equal(
        built.adjacency_matrix(format="dense"), state.recurrence(0.3)
    )


def test_radius_is_epsilon(series):
    a = RecurrenceNetwork(rule="radius", epsilon=0.5).build(series)
    b = RecurrenceNetwork(rule="epsilon", epsilon=0.5).build(series)
    assert a.edges == b.edges


@pytest.mark.parametrize("output", ["degrees", "stats"])
def test_output_modes_agree(series, output):
    full = RecurrenceNetwork(m=2, tau=3).build(series)
    part = RecurrenceNetwork(m=2, tau=3, output=output).build(series)
    assert part.edges is None
    np.testing.assert_array_equal(part.degree_sequence(), full.degree_sequence())


@pytest.mark.parametrize(
    "bad", [{"m": 0}, {"tau": 0}, {"metric": "cosine"}, {"rule": "nearest"}, {"k": 0}]
)
def test_bad_arguments_are_errors(series, bad):
    with pytest.raises(ValueError):
        RecurrenceNetwork(**bad).build(series)


def test_a_series_too_short_to_embed_is_an_error():
    with pytest.raises(ValueError, match="too few to embed"):
        RecurrenceNetwork(m=5, tau=5).build(np.arange(20.0))


def test_a_point_cloud_is_not_embedded_again():
    cloud = np.random.default_rng(2).random((40, 3))
    assert len(CoreRecurrenceNetwork(k=3).fit(cloud).transform()) == 40
    with pytest.raises(ValueError, match="already holds states"):
        CoreRecurrenceNetwork(k=3, m=2).fit(cloud).transform()


def test_target_density_picks_the_threshold(series):
    graph = CoreRecurrenceNetwork(m=2, target_density=0.1).fit(series).transform()
    assert nx.density(graph) >= 0.099


class TestAdaptiveThreshold:
    @pytest.mark.parametrize("metric", sorted(SCIPY))
    def test_reaches_the_density_in_the_embedded_space(self, metric):
        x = np.random.default_rng(3).standard_normal(300)
        built, _ = adaptive_recurrence_network(x, 0.05, m=4, tau=2, metric=metric)
        assert built.stats()["density"] == pytest.approx(0.05, abs=1e-3)


class TestWindows:
    @pytest.mark.parametrize("backend", ["rust", "python"])
    def test_options_reach_the_network(self, series, backend):
        options = {"m": 3, "tau": 2, "rule": "epsilon", "epsilon": 0.8}
        stats = build_windows(
            series, 50, 50, method="recurrence", backend=backend, **options
        )
        for w in range(3):
            built = RecurrenceNetwork(**options).build(series[50 * w : 50 * (w + 1)])
            assert stats["n_nodes"][w] == built.n_nodes == 46
            assert stats["n_edges"][w] == built.n_edges

    def test_no_embedding_unless_asked(self, series):
        stats = build_windows(series, 50, 50, method="recurrence")
        assert stats["n_nodes"].tolist() == [50, 50, 50]

    def test_misspelled_options_are_errors(self, series):
        with pytest.raises(TypeError, match="ruel"):
            build_windows(series, 50, method="recurrence", ruel="epsilon")

    def test_bad_options_are_errors_not_nan(self, series):
        with pytest.raises(ValueError, match="too short to embed"):
            build_windows(series, 20, method="recurrence", m=5, tau=5)
        with pytest.raises(ValueError):
            build_windows(series, 20, method="recurrence", epsilon=-1, rule="epsilon")

    def test_an_all_missing_window_is_still_nan(self, series):
        gappy = series.copy()
        gappy[50:100] = np.nan
        stats = build_windows(gappy, 50, 50, method="recurrence")
        assert np.isnan(stats["avg_degree"]).tolist() == [False, True, False]

    def test_sklearn_extractor_passes_them_on(self, series):
        panel = series.reshape(2, 75)
        out = RollingNetworkFeatureExtractor(
            method="recurrence", window=25, step=25, features=["n_nodes"], m=3, tau=2
        ).fit_transform(panel)
        assert out[:, 0].tolist() == [21, 21]


class TestPointCloudFunctions:
    def test_coincident_points_recur(self):
        cloud = np.zeros((4, 2))
        for metric in SCIPY:
            graph, matrix = epsilon_recurrence_optimized(cloud, 0.5, metric=metric)
            assert graph.number_of_edges() == 6
            assert matrix.toarray().tolist() == (1 - np.eye(4)).tolist()

    def test_ties_never_make_self_loops(self):
        cloud = np.round(np.random.default_rng(4).random((200, 2)) * 2)
        graph, matrix = knn_recurrence_optimized(cloud, 5)
        assert nx.number_of_selfloops(graph) == 0
        assert min(d for _, d in graph.degree()) >= 5
        assert set(matrix.data) == {1.0}

    def test_weights_are_distances(self):
        cloud = np.random.default_rng(6).random((30, 3))
        for metric, name in SCIPY.items():
            graph, _ = knn_recurrence_optimized(cloud, 3, metric=metric, weighted=True)
            gaps = cdist(cloud, cloud, name)
            for i, j, w in graph.edges(data="weight"):
                assert w == pytest.approx(gaps[i, j])

    def test_wide_points(self):
        cloud = np.random.default_rng(7).random((60, 25))
        graph, _ = knn_recurrence_optimized(cloud, 3)
        assert min(d for _, d in graph.degree()) >= 3

    def test_batch_matches_single(self):
        clouds = [np.random.default_rng(s).random((30, 2)) for s in range(3)]
        batch = parallel_recurrence_batch(clouds, k=3, n_jobs=2)
        for cloud, (graph, _) in zip(clouds, batch, strict=True):
            single, _ = knn_recurrence_optimized(cloud, 3)
            assert graph.edges == single.edges
