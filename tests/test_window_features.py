"""window_features against the builders and NetworkX."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ts2net import HVG, NVG, build_windows, window_features
from ts2net.api_windows import DEFAULT_WINDOW_FEATURES, WINDOW_FEATURES
from ts2net.sklearn import RollingNetworkFeatureExtractor


@pytest.fixture
def signal():
    rng = np.random.default_rng(0)
    return np.round(np.cumsum(rng.standard_normal(1500)), 1)


@pytest.mark.parametrize("method,builder", [("hvg", HVG), ("nvg", NVG)])
@pytest.mark.parametrize("limit", [None, 20])
def test_every_feature_matches_networkx(signal, method, builder, limit):
    found = window_features(
        signal, 128, 100, method=method, limit=limit, features=WINDOW_FEATURES
    )
    assert len(found) == (1500 - 128) // 100 + 1
    for w, (a, b) in enumerate(zip(found.start, found.stop, strict=True)):
        graph = builder(limit=limit).build(signal[a:b]).as_networkx()
        degree = np.array([d for _, d in graph.degree()])
        share = np.bincount(degree)[np.unique(degree)] / len(degree)
        expected = {
            "n_edges": graph.number_of_edges(),
            "avg_degree": degree.mean(),
            "std_degree": degree.std(),
            "min_degree": degree.min(),
            "max_degree": degree.max(),
            "density": nx.density(graph),
            "degree_entropy": -np.sum(share * np.log(share)),
            "avg_clustering": nx.average_clustering(graph),
            "avg_path_length": nx.average_shortest_path_length(graph),
        }
        for name, value in expected.items():
            assert found[name][w] == pytest.approx(value, abs=1e-12), (name, w)


def test_irreversibility_matches_the_whole_series_analysis(signal):
    from ts2net.causal import directed_visibility_analysis

    found = window_features(signal, len(signal), 1)["irreversibility"][0]
    whole = directed_visibility_analysis(signal).temporal_asymmetry_index
    assert found == pytest.approx(whole, abs=1e-12)
    assert found > 0


def test_missing_samples_blank_their_windows_and_keep_the_clock(signal):
    gappy = signal.copy()
    gappy[430] = np.nan
    whole, holed = window_features(signal, 100, 50), window_features(gappy, 100, 50)
    hit = (holed.start <= 430) & (430 < holed.stop)
    assert hit.sum() == 2
    assert np.isnan(holed.values[hit]).all()
    np.testing.assert_array_equal(holed.values[~hit], whole.values[~hit])


def test_tables_in_and_out(signal):
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    pair = np.column_stack([signal, -signal])
    expected = window_features(pair, 64, 32)
    for table in (
        pd.DataFrame(pair, columns=["up", "down"]),
        pl.DataFrame(pair, schema=["up", "down"]),
        pa.table({"up": pair[:, 0], "down": pair[:, 1]}),
    ):
        got = window_features(table, 64, 32)
        assert got.channels == ("up", "down")
        np.testing.assert_array_equal(got.values, expected.values)

    frame = got.to_pandas()
    assert list(frame.columns) == ["start", "stop", "channel", *DEFAULT_WINDOW_FEATURES]
    assert len(frame) == 2 * len(got)
    down = frame[frame.channel == "down"]
    np.testing.assert_array_equal(down.n_edges, got["n_edges"][:, 1])
    assert got.to_arrow().num_rows == len(frame)


def test_arrow_nulls_are_missing_not_zero():
    pa = pytest.importorskip("pyarrow")
    x = pa.array([1.0, None, 3.0, 2.0, 5.0, 4.0])
    edges = window_features(x, 3, 1)["n_edges"]
    assert np.isnan(edges).tolist() == [True, True, False, False]


def test_strided_input_is_read_correctly(signal):
    np.testing.assert_array_equal(
        window_features(signal[::2], 64).values,
        window_features(signal[::2].copy(), 64).values,
    )


@pytest.mark.parametrize("kwargs", [{}, {"limit": 10}])
@pytest.mark.parametrize("method", ["hvg", "nvg"])
def test_build_windows_is_unchanged_by_the_batch_path(signal, method, kwargs):
    batch = build_windows(signal, 128, 16, method=method, **kwargs)
    # numba is the per-window path.
    each = build_windows(signal, 128, 16, method=method, backend="numba", **kwargs)
    assert batch.keys() == each.keys()
    for name in batch:
        assert batch[name].dtype == each[name].dtype
        np.testing.assert_allclose(batch[name], each[name], rtol=1e-13)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 1},
        {"window": 5000},
        {"step": 0},
        {"method": "recurrence"},
        {"features": ["nope"]},
        {"features": []},
    ],
)
def test_bad_requests_are_value_errors(signal, kwargs):
    with pytest.raises(ValueError):
        window_features(signal, **{"window": 64, "step": 8, **kwargs})


class TestRollingExtractor:
    def test_default_features_are_unchanged(self, signal):
        panel = signal.reshape(5, 300)
        ext = RollingNetworkFeatureExtractor().fit(panel)
        assert ext.feature_names_ == [
            f"hvg_roll_{stat}_{agg}"
            for stat in ("n_nodes", "n_edges", "avg_degree", "std_degree")
            for agg in ("mean", "std")
        ]

    def test_graph_features_can_be_requested(self, signal):
        panel = signal.reshape(5, 300)
        ext = RollingNetworkFeatureExtractor(
            window=64, step=32, features=["degree_entropy", "n_nodes"]
        )
        out = ext.fit(panel).transform(panel)
        assert out.shape == (5, 4)
        entropy = window_features(panel[0], 64, 32)["degree_entropy"]
        assert out[0, 0] == pytest.approx(entropy.mean())

    def test_unknown_features_are_rejected(self, signal):
        """They used to vanish from the output without a word."""
        with pytest.raises(ValueError, match="unknown features"):
            RollingNetworkFeatureExtractor(features=["entropy"]).fit(
                signal.reshape(5, 300)
            )
