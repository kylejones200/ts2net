"""Natural visibility of decimal data and of unevenly sampled data."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from ts2net import HVG, NVG, build_windows, window_features
from ts2net.core.visibility.edges import visibility_edges


def exact(x, t=None):
    """Edges by the definition, in exact arithmetic on the decimals as printed."""
    x = [Fraction(str(v)) for v in x]
    t = range(len(x)) if t is None else [Fraction(str(v)) for v in t]
    return [
        [i, j]
        for i in range(len(x))
        for j in range(i + 1, len(x))
        if all(
            (x[k] - x[i]) * (t[j] - t[i]) < (x[j] - x[i]) * (t[k] - t[i])
            for k in range(i + 1, j)
        )
    ]


def walk(seed, decimals, n=60):
    steps = np.random.default_rng(seed).normal(0, 0.5, n)
    return np.round(np.cumsum(steps), decimals)


@pytest.mark.parametrize("backend", ["rust", "numba"])
@pytest.mark.parametrize("decimals", [0, 1, 2, 3])
def test_matches_exact_arithmetic(backend, decimals):
    if backend == "rust":
        pytest.importorskip("ts2net_rs")
    for seed in range(60):
        x = walk(seed, decimals)
        found, _ = visibility_edges(x, "nvg", backend=backend)
        assert found.tolist() == exact(x)


@pytest.mark.parametrize("scale", [0.1, 0.01, 3.7, 1e6, 1e-9])
def test_scaling_does_not_change_the_graph(scale):
    x = walk(0, 0, 300)
    np.testing.assert_array_equal(NVG().build(x * scale).edges, NVG().build(x).edges)


def test_an_offset_does_not_change_the_graph():
    x = walk(1, 1, 300)
    y = np.round(x + 1000, 1)
    np.testing.assert_array_equal(NVG().build(y).edges, NVG().build(x).edges)


def test_every_path_agrees_on_decimals():
    x = walk(2, 1, 400)
    edges = NVG().build(x).n_edges
    assert NVG(max_edges=10**6).build(x).n_edges == edges
    assert NVG(output="stats").build(x).n_edges == edges
    assert build_windows(x, 400, method="nvg", limit=400)["n_edges"][0] == edges
    table = window_features(x, 400, method="nvg", features=["n_edges"])
    assert table.values.item() == edges


class TestTimes:
    def test_matches_exact_arithmetic(self):
        rng = np.random.default_rng(3)
        for _ in range(60):
            t = np.cumsum(rng.integers(1, 20, 50)) / 10
            x = np.round(np.cumsum(rng.normal(0, 0.5, 50)), 1)
            for backend in ("rust", "numba"):
                found, _ = visibility_edges(x, "nvg", t=t, backend=backend)
                assert found.tolist() == exact(x, t)

    def test_even_times_change_nothing(self):
        x = walk(4, 1, 200)
        want = NVG().build(x).edges
        for t in (np.arange(200), 0.1 * np.arange(200), 1.7e9 + 60 * np.arange(200)):
            np.testing.assert_array_equal(NVG().build(x, t).edges, want)

    @pytest.mark.parametrize("zone", [None, "America/Chicago"])
    def test_dates(self, zone):
        days = np.cumsum(np.random.default_rng(5).integers(1, 5, 80))
        dates = pd.Timestamp("2024-01-01", tz=zone) + pd.to_timedelta(24 * days, "h")
        x = walk(6, 1, 80)
        want = NVG().build(x, days).edges
        np.testing.assert_array_equal(NVG().build(x, dates).edges, want)
        np.testing.assert_array_equal(NVG().build(x, pd.Series(dates)).edges, want)

    def test_missing_values_leave_a_gap(self):
        # In time the last value stands on the line through the first two.
        # Closed up it stands above, and the first one sees it.
        x = np.array([0.0, 1.0, np.nan, 3.0])
        assert np.asarray(NVG().build(x).edges).tolist() == [[0, 1], [0, 2], [1, 2]]
        assert NVG().build(x, np.arange(4)).n_edges == 2

    def test_weights_use_the_times(self):
        built = NVG(weight_mode="slope").build([0.0, 4.0, 2.0], [0, 2, 3])
        np.testing.assert_allclose(built.adjacency_matrix().toarray()[0, 1], 2.0)
        built = NVG(weight_mode="time_gap").build([0.0, 4.0, 2.0], [0, 2, 3])
        np.testing.assert_allclose(built.adjacency_matrix().toarray()[0, 1], 2.0)

    @pytest.mark.parametrize(
        "t,message",
        [
            ([0, 1], "shape"),
            ([0, 1, 1], "increasing"),
            ([0, 2, 1], "increasing"),
            ([0, np.nan, 2], "NaN"),
            (pd.to_datetime(["2024-01-01", None, "2024-01-03"]), "missing"),
        ],
    )
    def test_rejects(self, t, message):
        with pytest.raises(ValueError, match=message):
            NVG().build([1.0, 3.0, 2.0], t)


def test_hvg_never_compares_slopes():
    x = walk(7, 1, 300)
    np.testing.assert_array_equal(
        HVG().build(x).edges, HVG().build(np.round(10 * x)).edges
    )
