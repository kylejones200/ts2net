"""Exact expectations and test sizes for visibility-graph inference."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from ts2net import HVG
from ts2net.stats import (
    compute_network_metric_significance,
    coupling_test,
    degree_exponent,
    hvg_expected_edges,
    visibility_test,
)
from ts2net.stats.visibility_inference import INDEPENDENT_EXPONENT, _latent_gaussian

pytest.importorskip("ts2net_rs")


def autoregression(rng, n, phi):
    noise = rng.standard_normal(n + 200)
    x = np.zeros(n + 200)
    for i in range(1, n + 200):
        x[i] = phi * x[i - 1] + noise[i]
    return x[200:]


def logistic(n, x0=0.3):
    x = np.empty(n)
    x[0] = x0
    for i in range(n - 1):
        x[i + 1] = 4 * x[i] * (1 - x[i])
    return x


class TestExpectedEdges:
    @pytest.mark.parametrize(
        "values",
        [
            [5],
            [1, 2],
            [3, 3],
            [1, 1, 2],
            [1, 2, 2],
            [1, 2, 3, 4, 5, 6],
            [0, 0, 0, 1, 1, 2],
            [0, 0, 1, 1, 2, 2, 2],
            [4, 4, 4, 4, 4],
            [0, 1, 1, 1, 1, 7, 9],
        ],
    )
    def test_equals_the_average_over_every_ordering(self, values):
        counts = [
            HVG().build(np.array(order, float)).n_edges if len(order) > 1 else 0
            for order in permutations(values)
        ]
        assert hvg_expected_edges(values) == pytest.approx(np.mean(counts), abs=1e-12)

    def test_reduces_to_the_harmonic_form(self):
        n = 1000
        harmonic = np.sum(1 / np.arange(1, n + 1))
        found = hvg_expected_edges(np.random.default_rng(0).random(n))
        assert found == pytest.approx(2 * n - 2 * harmonic)

    def test_a_long_coin_sequence_has_mean_degree_two_and_a_half(self):
        x = np.random.default_rng(1).integers(0, 2, 200_000).astype(float)
        assert 2 * hvg_expected_edges(x) / len(x) == pytest.approx(2.5, abs=0.01)
        observed = HVG(output="stats").build(x).stats()["avg_degree"]
        assert observed == pytest.approx(2 * hvg_expected_edges(x) / len(x), abs=0.01)


class TestDegreeExponent:
    @pytest.mark.parametrize("draw", ["standard_normal", "random", "standard_cauchy"])
    def test_independent_values_give_ln_three_halves(self, draw):
        x = getattr(np.random.default_rng(2), draw)(200_000)
        assert degree_exponent(x) == pytest.approx(INDEPENDENT_EXPONENT, abs=0.01)

    def test_correlated_noise_and_chaos_fall_on_opposite_sides(self):
        noise = autoregression(np.random.default_rng(3), 50_000, 0.8)
        assert degree_exponent(logistic(50_000)) < INDEPENDENT_EXPONENT
        assert degree_exponent(noise) > INDEPENDENT_EXPONENT

    def test_the_full_range_cannot_tell_them_apart(self):
        # The mean degree is 4 for both, which fixes this estimate.
        for x in (logistic(50_000), np.random.default_rng(4).random(50_000)):
            assert degree_exponent(x, k_min=2) == pytest.approx(
                INDEPENDENT_EXPONENT, abs=0.01
            )


class TestLatentGaussian:
    def test_undoes_the_attenuation_of_rounding(self):
        x = autoregression(np.random.default_rng(5), 40_000, 0.8)

        def lag1(v):
            return np.corrcoef(v[1:], v[:-1])[0, 1]

        rounded = np.round(x / 2)
        assert lag1(rounded) < 0.76
        assert lag1(_latent_gaussian(rounded)) == pytest.approx(0.8, abs=0.015)

    def test_ignores_increasing_transforms(self):
        x = np.round(autoregression(np.random.default_rng(6), 500, 0.6))
        np.testing.assert_allclose(_latent_gaussian(x), _latent_gaussian(np.exp(x)))

    @pytest.mark.parametrize("n", [16, 17])
    def test_short_and_two_valued(self, n):
        x = np.zeros(n)
        x[3] = 1
        assert np.isfinite(_latent_gaussian(x)).all()


class TestVisibilityTest:
    @pytest.mark.parametrize("transform", [lambda v: v, np.exp, np.round])
    def test_holds_its_size_on_linear_noise(self, transform):
        rng = np.random.default_rng(7)
        rejected = np.zeros(3)
        trials = 200
        for t in range(trials):
            x = transform(autoregression(rng, 300, 0.6))
            rejected += visibility_test(x, n_surrogates=39, seed=t).p_value <= 0.05
        # 0.05 plus four binomial standard errors.
        assert (rejected / trials < 0.05 + 4 * np.sqrt(0.05 * 0.95 / trials)).all()

    def test_detects_chaos_that_has_no_autocorrelation(self):
        x = logistic(1000)
        assert abs(np.corrcoef(x[1:], x[:-1])[0, 1]) < 0.1
        out = visibility_test(x)
        assert (out.p_adjusted <= 0.01).all()

    def test_a_reversible_nonlinear_series_is_not_called_irreversible(self):
        rng = np.random.default_rng(8)
        half = logistic(400)
        x = np.concatenate([half, half[::-1]]) + 1e-9 * rng.random(800)
        assert visibility_test(x)["irreversibility"]["p_value"] > 0.05

    def test_the_two_nulls_answer_different_questions(self):
        x = autoregression(np.random.default_rng(9), 1000, 0.8)
        entropy = "degree_entropy"
        shuffled = visibility_test(x, null="independent")[entropy]["p_value"]
        linear = visibility_test(x, null="linear")[entropy]["p_value"]
        assert shuffled <= 0.01 < linear

    def test_is_reproducible_and_reports_consistently(self):
        x = autoregression(np.random.default_rng(10), 300, 0.5)
        a, b = visibility_test(x, seed=3), visibility_test(x, seed=3)
        np.testing.assert_array_equal(a.p_value, b.p_value)
        assert (a.p_adjusted >= a.p_value).all()
        assert a.p_value.min() >= 1 / 200
        assert a.to_pandas().loc["degree_entropy", "observed"] == a.observed[0]

    def test_a_feature_every_surrogate_shares_is_not_significant(self):
        x = np.random.default_rng(11).random(200)
        out = visibility_test(x, features=["min_degree", "degree_entropy"], limit=1)
        assert out["min_degree"]["p_value"] == 1.0

    def test_coarse_persistent_data_do_not_look_nonlinear(self):
        # Surrogates built from the spectrum of the rounded values themselves
        # reject about half of these.
        rng = np.random.default_rng(12)
        trials = 100
        rejected = sum(
            visibility_test(
                2 * np.round(autoregression(rng, 1000, 0.95) / 2),
                n_surrogates=39,
                seed=t,
            )["degree_entropy"]["p_value"]
            <= 0.05
            for t in range(trials)
        )
        assert rejected / trials < 0.15

    @pytest.mark.parametrize(
        "x,kwargs",
        [
            (np.ones(50), {}),
            (np.arange(5.0), {}),
            (np.r_[np.arange(40.0), np.nan], {}),
            (np.random.default_rng(0).random(50), {"null": "phase"}),
            (np.random.default_rng(0).random(50), {"features": ["nope"]}),
        ],
    )
    def test_rejects(self, x, kwargs):
        with pytest.raises(ValueError):
            visibility_test(x, **kwargs)


class TestCouplingTest:
    options = {"joint_recurrence": {"dimension": 1, "delay": 1}}

    @pytest.mark.parametrize(
        "measure", ["mutual_information", "edge_overlap", "joint_recurrence"]
    )
    def test_detects_coupling(self, measure):
        rng = np.random.default_rng(13)
        x = autoregression(rng, 500, 0.7)
        y = x + rng.standard_normal(500)
        options = self.options.get(measure, {})
        out = coupling_test(x, y, measure=measure, n_surrogates=99, **options)
        assert out.p_value == 0.01

    def test_autocorrelation_does_not_pass_for_coupling(self):
        rng = np.random.default_rng(14)
        trials = 200
        rejected = sum(
            coupling_test(
                autoregression(rng, 200, 0.8),
                autoregression(rng, 200, 0.8),
                n_surrogates=19,
                seed=t,
            ).p_value
            <= 0.05
            for t in range(trials)
        )
        assert rejected / trials < 0.05 + 4 * np.sqrt(0.05 * 0.95 / trials)

    def test_rejects(self):
        x = np.random.default_rng(15).random(100)
        with pytest.raises(ValueError, match="differ in length"):
            coupling_test(x, x[:-1])
        with pytest.raises(ValueError, match="shifts"):
            coupling_test(x, x, min_shift=49)
        with pytest.raises(ValueError, match="measure"):
            coupling_test(x, x, measure="correlation")


class TestNullModels:
    def test_p_values_are_ranks_and_never_zero(self):
        x = np.arange(100.0)
        out = compute_network_metric_significance(
            x,
            lambda v: HVG(output="stats").build(v).n_edges,
            n_surrogates=99,
            rng=np.random.default_rng(0),
        )
        assert out.p_value == pytest.approx(0.02)

    def test_a_constant_metric_is_not_significant(self):
        out = compute_network_metric_significance(
            np.random.default_rng(1).random(50), len, n_surrogates=20
        )
        assert out.p_value == 1.0
        assert out.z_score == 0.0
        assert not out.significant

    def test_phase_surrogates_warn_about_ties(self):
        x = np.round(np.random.default_rng(2).standard_normal(100))
        with pytest.warns(UserWarning, match="do not repeat values"):
            compute_network_metric_significance(x, np.std, "phase", n_surrogates=5)
