"""Networks, tracking, plots and loaders against answers worked out by hand."""

from datetime import datetime, timedelta

import networkx as nx
import numpy as np
import pytest

from ts2net import HVG, NVG, RecurrenceNetwork, TransitionNetwork
from ts2net.dynamic.communities import partition_overlap, track_communities
from ts2net.dynamic.roles import node_role_evolution, node_roles
from ts2net.graphs.correlation import correlation_network, partial_correlation_network
from ts2net.graphs.dynamic import RollingGraphSequence, edge_persistence
from ts2net.graphs.recurrence import cross_recurrence_network
from ts2net.networks import core
from ts2net.networks.communities import detect_communities
from ts2net.viz.graph import (
    build_ordinal_partition_graph,
    build_recurrence_graph,
    build_visibility_graph,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestCorrelationNetworks:
    @pytest.mark.parametrize(
        "build", [correlation_network, partial_correlation_network]
    )
    def test_threshold_and_epsilon(self, build, rng):
        z = rng.standard_normal(300)
        data = rng.standard_normal((5, 300))
        data[1] = z + 0.1 * data[1]
        data[0] = z + 0.1 * data[0]
        linked, corr, dist = build(data, rule="threshold", threshold=0.6)
        assert list(linked.edges) == [(0, 1)]
        assert linked[0][1]["weight"] == pytest.approx(abs(corr[0, 1]))
        near, _, _ = build(data, rule="epsilon", epsilon=dist[0, 1] + 1e-9)
        assert list(near.edges) == [(0, 1)]
        full, _, _ = build(data, rule="complete")
        assert full.number_of_edges() == 10


class TestDensities:
    def test_cross_recurrence_reaches_its_target(self, rng):
        _, matrix = cross_recurrence_network(*rng.standard_normal((2, 200)))
        assert np.mean(matrix) == pytest.approx(0.05, abs=0.003)

    def test_approximate_radius_graph(self, rng):
        graph, density = core.net_enn_approx(rng.random((50, 2)), 0.1)
        assert density == pytest.approx(0.1, abs=0.001)
        assert graph.number_of_edges() == round(0.1 * 50 * 49 / 2)

    def test_nearest_neighbours_without_self(self):
        dist = np.abs(np.subtract.outer([0.0, 0.0, 5.0], [0.0, 0.0, 5.0]))
        graph = core.net_knn(dist, 2)
        assert graph.number_of_edges() == 3
        assert nx.number_of_selfloops(graph) == 0


class TestCountsOnlyGraphs:
    @pytest.mark.parametrize("output", ["stats", "degrees"])
    @pytest.mark.parametrize("kind", [HVG, NVG, RecurrenceNetwork, TransitionNetwork])
    def test_they_are_not_passed_off_as_empty(self, kind, output, rng):
        built = kind(output=output).build(rng.standard_normal(60))
        for convert in (built.as_networkx, built.adjacency_matrix):
            with pytest.raises(ValueError, match="output='edges'"):
                convert()


class TestTransitionSummaries:
    def test_loops_are_not_density(self, rng):
        built = TransitionNetwork(order=2).build(rng.standard_normal(300))
        assert built.stats()["density"] == 1.0

    def test_triangles_match_networkx(self, rng):
        built = TransitionNetwork(order=3).build(rng.standard_normal(300))
        graph = nx.Graph(built.as_networkx())
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
        expected = sum(nx.triangles(graph).values()) // 3
        assert built.stats(include_triangles=True)["triangles"] == expected


class TestClearance:
    def test_natural_visibility(self, rng):
        x = rng.standard_normal(80)

        def gap(i, j):
            slope = (x[j] - x[i]) / (j - i)
            return min(x[i] + slope * (k - i) - x[k] for k in range(i + 1, j))

        built = NVG(weighted="min_clearance").build(x)
        drawn = build_visibility_graph(x, kind="nvg", weighted="min_clearance").graph
        for i, j, weight in built.edges:
            expected = gap(i, j) if j - i > 1 else np.inf
            assert weight == pytest.approx(expected, abs=1e-12)
            assert weight >= 0
            assert drawn[i][j]["weight"] == pytest.approx(weight, abs=1e-12)

    def test_uneven_sampling(self):
        t = np.array([0.0, 1.0, 4.0])
        built = NVG(weighted="min_clearance").build(np.array([0.0, 0.0, 4.0]), t=t)
        assert {(i, j): w for i, j, w in built.edges}[0, 2] == pytest.approx(1.0)

    def test_horizontal_visibility(self):
        built = HVG(weighted="min_clearance").build(np.array([3.0, 1.0, 2.0]))
        assert {(i, j): w for i, j, w in built.edges}[0, 2] == 1.0


class TestDrawnGraphs:
    def test_undirected_transitions_keep_every_count(self, rng):
        x = rng.standard_normal(300)
        drawn = build_ordinal_partition_graph(x, embed_dim=3, directed=False)
        assert sum(d["weight"] for *_, d in drawn.graph.edges(data=True)) == 297

    @pytest.mark.parametrize("scale", [1e-14, 1.0, 1e9])
    def test_jitter_does_not_depend_on_units(self, scale, rng):
        x = rng.integers(0, 4, 200).astype(float)
        a = build_ordinal_partition_graph(x, embed_dim=3, tie_break="jitter")
        b = build_ordinal_partition_graph(x * scale, embed_dim=3, tie_break="jitter")
        assert nx.utils.graphs_equal(a.graph, b.graph)

    def test_directed_recurrence_goes_both_ways(self, rng):
        drawn = build_recurrence_graph(
            rng.standard_normal(60), knn=2, knn_mode="directed"
        )
        limit = drawn.meta["eps_threshold"]
        for u, v, data in drawn.graph.edges(data=True):
            assert data["dist"] > limit or drawn.graph.has_edge(v, u)

    def test_theiler_window_holds_for_neighbours(self, rng):
        drawn = build_recurrence_graph(
            np.cumsum(rng.standard_normal(60)),
            knn=2,
            knn_mode="directed",
            theiler_window=5,
        )
        assert min(abs(u - v) for u, v in drawn.graph.edges) > 5

    def test_degree_plot_keeps_the_largest_degree(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from ts2net.viz.plots import plot_degree_ccdf

        fig, ax = plot_degree_ccdf(np.array([2, 2, 3, 4, 4, 5]))
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [1, 4 / 6, 3 / 6, 1 / 6])
        plt.close(fig)

    def test_feature_map_from_rows_and_integers(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from ts2net.viz.plots import plot_window_feature_map

        rows = [{"a": i, "b": i * i} for i in range(5)]
        fig, ax = plot_window_feature_map(rows)
        drawn = np.asarray(ax.images[0].get_array())
        a = np.arange(5)
        np.testing.assert_allclose(drawn[0], (a - 2) / np.sqrt(2))
        assert drawn.shape == (2, 5)
        plt.close(fig)


class TestTracking:
    def test_partition_overlap(self):
        a = {0: 0, 1: 0, 2: 1, 3: 1}
        assert partition_overlap(a, {0: 7, 1: 7, 2: 3, 3: 3}) == 1.0
        # Pairs {01, 23} against {01, 02, 12}: one shared of four
        assert partition_overlap(a, {0: 0, 1: 0, 2: 0, 3: 1}) == 0.25
        assert np.isnan(partition_overlap(a, {9: 0}))

    def test_a_still_graph_is_stable(self):
        graph = nx.barbell_graph(5, 0)
        assert track_communities([graph, graph])["stability"].tolist() == [1.0]

    def test_a_ring_has_no_hubs(self):
        assert "hub" not in node_roles(nx.cycle_graph(10)).values()
        assert node_roles(nx.star_graph(9))[0] == "hub"

    def test_late_nodes_line_up_with_their_window(self):
        found = node_role_evolution([nx.path_graph(2), nx.path_graph(3)])
        assert found[2][0] is None and found[2][1] is not None
        assert all(len(roles) == 2 for roles in found.values())

    def test_visibility_edges_last_as_long_as_their_samples(self, rng):
        x = rng.standard_normal(60)
        seq = RollingGraphSequence.from_series(x, window=20, step=5)
        assert set(seq.graphs_nx[2]) == set(range(10, 30))
        assert set(seq.persistence().values()) == {1.0}

    def test_persistence_counts_windows_with_both_nodes(self):
        first, second = nx.path_graph(3), nx.path_graph(3)
        second.remove_edge(0, 1)
        third = nx.Graph([(2, 3)])
        found = edge_persistence([first, second, third])
        assert found == {(0, 1): 0.5, (1, 2): 1.0, (2, 3): 1.0}


class TestDynamicWorkflow:
    def test_default_options_look_at_real_edges(self, rng):
        from ts2net.dynamic import run_dynamic_analysis

        found = run_dynamic_analysis(rng.standard_normal(120), window=30, step=10)
        assert found.persistence
        roles = {role for path in found.roles.values() for role in path}
        assert "hub" in roles and "isolate" not in roles

    def test_noise_is_seldom_anomalous(self, rng):
        from ts2net.dynamic import run_dynamic_analysis

        flagged = 0
        for _ in range(60):
            x = rng.standard_normal(600)
            found = run_dynamic_analysis(x, window=50, step=50)
            flagged += len(found.anomalous_windows()) > 0
        assert flagged / 60 < 0.25

    def test_a_planted_window_is_found(self, rng):
        from ts2net.dynamic import run_dynamic_analysis

        x = rng.standard_normal(1000)
        x[500:550] = np.sin(np.arange(50) / 8)
        found = run_dynamic_analysis(x, window=50, step=25)
        assert found.anomalous_windows().tolist() == [20]

    def test_overrides_leave_the_callers_spec_alone(self, rng):
        from ts2net.dynamic import DynamicWorkflowSpec, run_dynamic_analysis

        spec = DynamicWorkflowSpec(window=30, step=10)
        run_dynamic_analysis(rng.standard_normal(120), spec, window=40)
        assert spec.window == 30

    def test_misspelled_options_are_refused(self, rng):
        from ts2net.dynamic import run_dynamic_analysis

        x = rng.standard_normal(120)
        with pytest.raises(TypeError, match="windw"):
            run_dynamic_analysis(x, windw=30)
        with pytest.raises(ValueError, match="regime_metric"):
            run_dynamic_analysis(x, window=30, regime_metric="degree")


class TestCommunitiesOnDistances:
    @pytest.mark.parametrize("method", ["louvain", "greedy"])
    def test_close_points_belong_together(self, method, rng):
        from scipy.spatial.distance import cdist

        from ts2net.multivariate import net_weighted

        points = np.vstack([rng.normal(0, 0.3, (8, 2)), rng.normal(6, 0.3, (8, 2))])
        graph, _ = net_weighted(cdist(points, points))
        labels = detect_communities(graph, method=method)
        assert len({labels[i] for i in range(8)}) == 1
        assert len({labels[i] for i in range(8, 16)}) == 1
        assert labels[0] != labels[8]


class TestEstimators:
    def test_clone_and_grid_search_see_builder_options(self, rng):
        from sklearn.base import clone

        from ts2net.sklearn import (
            NetworkFeatureExtractor,
            RollingNetworkFeatureExtractor,
        )

        for kind in (NetworkFeatureExtractor, RollingNetworkFeatureExtractor):
            copy = clone(kind(method="nvg", limit=5))
            assert copy.get_params()["limit"] == 5
            assert copy.set_params(limit=7).builder_kwargs == {"limit": 7}
        x = rng.standard_normal((3, 60))
        short = clone(NetworkFeatureExtractor(method="nvg", limit=2)).fit_transform(x)
        full = NetworkFeatureExtractor(method="nvg").fit_transform(x)
        assert not np.allclose(short, full)


class TestLoaders:
    @pytest.fixture
    def path(self, tmp_path):
        pl = pytest.importorskip("polars")
        times = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(6)]
        frame = pl.DataFrame(
            {
                "t": times,
                "v": [1.0, float("nan"), 3.0, float("inf"), 5.0, 6.0],
                "note": ["a", None, "c", "d", "e", None],
            }
        )
        out = tmp_path / "x.parquet"
        frame.write_parquet(out)
        return str(out)

    @staticmethod
    def load(path, **options):
        from ts2net.io_polars import load_series_from_parquet_polars

        return load_series_from_parquet_polars(path, "t", "v", **options)

    def test_times_stay_level_with_values(self, path):
        times, values = self.load(path, columns_extra=["note"])
        assert values.tolist() == [1, 3, 5, 6]
        assert [int(str(t)[11:13]) for t in times] == [0, 2, 4, 5]

    def test_a_bad_reading_does_not_spoil_its_bucket(self, path):
        assert self.load(path, freq="2h")[1].tolist() == [1, 3, 5.5]

    def test_unknown_aggregation(self, path):
        with pytest.raises(ValueError, match="Unknown agg"):
            self.load(path, freq="2h", agg="mode")

    def test_bounds_with_a_time_zone(self, path):
        for start in ("2024-01-01 02:00:00", "2024-01-01T02:00:00Z"):
            assert self.load(path, tz="UTC", start=start)[1].tolist() == [3, 5, 6]

    def test_group_names(self):
        pl = pytest.importorskip("polars")
        from ts2net.io_adapters import from_polars

        frame = pl.DataFrame({"id": ["a", "a", "b"], "v": [1.0, 2.0, 3.0]})
        assert list(from_polars(frame, "v", group_col="id")) == ["a", "b"]
