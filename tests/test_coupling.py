"""Networks that compare series on a shared clock."""

from __future__ import annotations

import numpy as np
import pytest

from ts2net import HVG
from ts2net.multivariate import (
    cross_visibility,
    cross_visibility_graph,
    joint_recurrence,
    multichannel_visibility,
)


@pytest.fixture
def rng():
    return np.random.default_rng(11)


class TestMultichannelVisibility:
    def test_against_hand_computed_layers(self):
        # HVG of a: 01 12 23. HVG of b: 01 12 13 23, for four distinct edges.
        x = np.array([[1, 1], [2, 2], [3, 1], [4, 2]], dtype=float)
        net = multichannel_visibility(x)
        assert net["x0"].edges == [(0, 1), (1, 2), (2, 3)]
        assert net["x1"].edges == [(0, 1), (1, 2), (1, 3), (2, 3)]
        assert net.average_edge_overlap() == pytest.approx(7 / (2 * 4))
        assert net.pairwise_edge_overlap()[0, 1] == pytest.approx(3 / 4)
        # Degrees (1,2,2,1) and (1,3,2,2).
        joint = [((1, 1), 0.25), ((2, 3), 0.25), ((2, 2), 0.25), ((1, 2), 0.25)]
        pa, pb = {1: 0.5, 2: 0.5}, {1: 0.25, 2: 0.5, 3: 0.25}
        expected = sum(p * np.log(p / (pa[a] * pb[b])) for (a, b), p in joint)
        found = net.interlayer_mutual_information()
        assert found[0, 1] == found[1, 0] == pytest.approx(expected)
        assert found[0, 0] == pytest.approx(np.log(2))

    def test_scale_free_and_orders_coupling(self, rng):
        base = rng.standard_normal(3000)
        near = 1000 * base + 5 + 200 * rng.standard_normal(3000)
        x = np.column_stack([base, 40 * base - 3, near, rng.standard_normal(3000)])
        net = multichannel_visibility(x)
        overlap, information = (
            net.pairwise_edge_overlap(),
            net.interlayer_mutual_information(),
        )
        for matrix in (overlap, information):
            same, similar, unrelated = matrix[0, 1:]
            assert same > similar > unrelated
        assert overlap[0, 1] == 1.0

    def test_export(self, rng):
        multiplex = multichannel_visibility(rng.random((50, 3))).to_multiplex()
        assert multiplex.layer_names() == ["x0", "x1", "x2"]
        assert multiplex.n_nodes == 50

    @pytest.mark.parametrize(
        "x", [np.zeros(10), np.zeros((10, 1)), np.array([[1.0, np.nan], [2.0, 3.0]])]
    )
    def test_rejects(self, x):
        with pytest.raises(ValueError):
            multichannel_visibility(x)


class TestJointRecurrence:
    def test_matches_the_definition(self, rng):
        x = rng.random((60, 2))
        dims, delays, theiler = (3, 2), (1, 4), 2
        out = joint_recurrence(
            x, dimension=dims, delay=delays, recurrence_rate=0.2, theiler=theiler
        )
        n = 60 - 4
        expected = []
        for i in range(n):
            for j in range(i + theiler + 1, n):
                near = all(
                    max(
                        abs(x[i + d * tau, c] - x[j + d * tau, c]) for d in range(m)
                    )
                    <= out.thresholds[c]
                    for c, (m, tau) in enumerate(zip(dims, delays, strict=True))
                )
                if near:
                    expected.append((i, j))
        assert out.graph.n_nodes == n
        assert out.graph.edges == expected
        np.testing.assert_allclose(out.channel_rates, 0.2, atol=1e-3)
        eligible = (n - theiler) * (n - theiler - 1) / 2
        assert out.joint_rate == pytest.approx(len(expected) / eligible)

    def test_lift_separates_coupled_from_unrelated(self, rng):
        a = rng.standard_normal(800)
        coupled = np.column_stack([a, a + 0.1 * rng.standard_normal(800)])
        unrelated = rng.standard_normal((800, 2))
        options = {"dimension": 1, "delay": 1}
        assert joint_recurrence(coupled, **options).lift > 5
        assert joint_recurrence(unrelated, **options).lift == pytest.approx(1, abs=0.15)

    def test_ties_report_the_rate_reached(self):
        x = np.tile([0.0, 0.0, 1.0], 30)
        out = joint_recurrence(np.column_stack([x, x]), dimension=1, delay=1)
        assert out.thresholds.tolist() == [0, 0]
        assert out.channel_rates[0] > 0.05

    @pytest.mark.parametrize(
        "bad",
        [
            {"dimension": [2]},
            {"recurrence_rate": 1.0},
            {"metric": "cosine"},
            {"theiler": -1},
            {"theiler": 500},
        ],
    )
    def test_rejects(self, rng, bad):
        with pytest.raises(ValueError):
            joint_recurrence(rng.random((50, 2)), **{"dimension": 2, "delay": 1, **bad})


class TestCrossVisibility:
    def test_matches_the_published_inequalities(self, rng):
        x, y = rng.integers(0, 5, (2, 50)).astype(float)
        expected = []
        for i in range(50):
            for j in range(i + 1, 50):
                k = np.arange(i + 1, j)
                gap = (y[k] - y[i]) * (j - i) - (x[j] - x[i]) * (k - i)
                if np.all(gap <= 0) or np.all(gap >= 0):
                    expected.append((i, j))
        assert cross_visibility(x, y, normalize=False).edges == expected

    def test_direction_and_scale(self, rng):
        x, y = rng.standard_normal((2, 200))
        forward = cross_visibility(x, y)
        assert forward.edges != cross_visibility(y, x).edges
        assert forward.edges == cross_visibility(8 * x, 4 * y).edges

    def test_rejects(self):
        with pytest.raises(ValueError, match="same length"):
            cross_visibility(np.arange(3.0), np.arange(4.0))
        with pytest.raises(ValueError, match="constant"):
            cross_visibility(np.ones(5), np.arange(5.0))


@pytest.mark.parametrize("n1,n2", [(12, 12), (5, 20)])
def test_cross_visibility_graph_is_the_seam_of_the_joined_series(rng, n1, n2):
    a = rng.integers(0, 6, n1).astype(float)
    b = rng.integers(0, 6, n2).astype(float)
    graph, matrix = cross_visibility_graph(a, b)
    joined = HVG().build(np.concatenate([a, b])).edges
    assert sorted(graph.edges()) == [(i, j) for i, j in joined if i < n1 <= j]
    assert matrix.shape == (n1 + n2, n1 + n2)


def test_cross_visibility_strength_rises_with_coupling(rng):
    from ts2net.multivariate import coupling_strength

    x, noise = rng.standard_normal((2, 800))
    scores = [
        coupling_strength(
            x, c * x + np.sqrt(1 - c * c) * noise, method="cross_visibility"
        )["coupling_strength"]
        for c in (0.0, 0.5, 0.9, 1.0)
    ]
    assert scores == sorted(scores)
    assert scores[0] < 0.5
    assert scores[-1] == pytest.approx(1.0)
