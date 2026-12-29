"""Granger causality and transfer entropy against theory and for their error rates."""

from __future__ import annotations

import numpy as np
import pytest

from ts2net.causal import granger_causality, transfer_entropy, transfer_entropy_test
from ts2net.causal.transfer_entropy import _discrete_information


def driven(rng, n, strength, lag=1):
    x, y = rng.standard_normal((2, n))
    for t in range(1, n):
        x[t] += 0.5 * x[t - 1]
    for t in range(lag, n):
        y[t] += 0.6 * y[t - 1] + strength * x[t - lag]
    return x, y


def autoregression(rng, n, phi):
    x = rng.standard_normal(n)
    for t in range(1, n):
        x[t] += phi * x[t - 1]
    return x


# Four binomial standard errors above 0.05.
def limit(trials):
    return 0.05 + 4 * np.sqrt(0.05 * 0.95 / trials)


class TestGranger:
    def test_matches_statsmodels(self):
        stattools = pytest.importorskip("statsmodels.tsa.stattools")
        x, y = driven(np.random.default_rng(0), 300, 0.1)
        ours = granger_causality(x, y, order=3)
        theirs = stattools.grangercausalitytests(np.column_stack([y, x]), [3])
        f, p, *_ = theirs[3][0]["ssr_ftest"]
        assert ours["f_stat"] == pytest.approx(f)
        assert ours["p_value"] == pytest.approx(p)

    @pytest.mark.parametrize("max_lag", [1, 5, 10])
    def test_more_lags_do_not_add_false_positives(self, max_lag):
        rng = np.random.default_rng(1)
        trials = 500
        false = sum(
            granger_causality(
                autoregression(rng, 400, 0.6), autoregression(rng, 400, 0.6), max_lag
            )["p_value"]
            <= 0.05
            for _ in range(trials)
        )
        assert false / trials < limit(trials)

    @pytest.mark.parametrize("lag", [1, 3, 5])
    def test_finds_the_lag(self, lag):
        x, y = driven(np.random.default_rng(2), 800, 0.5, lag)
        out = granger_causality(x, y)
        assert out["best_lag"] == lag
        assert out["p_value"] < 1e-10
        assert granger_causality(y, x)["p_value"] > 0.01

    def test_controls_remove_a_shared_driver(self):
        rng = np.random.default_rng(3)
        z = rng.standard_normal(500)
        x = np.r_[0, z[:-1]] + 0.3 * rng.standard_normal(500)
        y = np.r_[0, 0, z[:-2]] + 0.3 * rng.standard_normal(500)
        assert granger_causality(x, y)["p_value"] < 1e-10
        assert granger_causality(x, y, controls=[z], order=2)["p_value"] > 0.05

    def test_constant_and_perfectly_predicted(self):
        noise = np.random.default_rng(4).standard_normal(100)
        assert granger_causality(noise, np.ones(100))["p_value"] == 1.0
        assert granger_causality(np.ones(100), noise)["p_value"] == 1.0
        assert granger_causality(noise, np.arange(100.0))["p_value"] == 1.0
        copy = granger_causality(noise, np.r_[0, noise[:-1]])
        assert copy["p_value"] < 1e-100
        assert np.isfinite(copy["bits"])

    def test_rejects(self):
        x = np.arange(12.0)
        with pytest.raises(ValueError, match="too few"):
            granger_causality(x, x)
        with pytest.raises(ValueError, match="length"):
            granger_causality(x, x[:-1])
        with pytest.raises(ValueError, match="at least 1"):
            granger_causality(x, x, max_lag=0)


class TestTransferEntropy:
    @pytest.mark.parametrize("strength", [0.0, 0.3, 0.8])
    def test_matches_the_gaussian_value(self, strength):
        # For Gaussian data transfer entropy equals the Granger measure.
        x, y = driven(np.random.default_rng(5), 200_000, strength)
        exact = granger_causality(x, y, order=1)["bits"]
        found = transfer_entropy(x[:5000], y[:5000], history=1, k=5)
        assert found == pytest.approx(exact, abs=0.03)

    def test_is_large_for_a_copy(self):
        # The previous nearest-neighbour formula gave exactly zero.
        x = np.random.default_rng(6).standard_normal(1000)
        copy = np.r_[0, x[:-1]]
        assert transfer_entropy(x, copy) > 2
        assert abs(transfer_entropy(copy, x)) < 0.05

    def test_ignores_increasing_transforms(self):
        x, y = driven(np.random.default_rng(7), 500, 0.5)
        assert transfer_entropy(np.exp(x), y**3) == pytest.approx(
            transfer_entropy(x, y), abs=0.02
        )

    def test_discrete_against_a_known_channel(self):
        # y repeats the last x and flips it one time in ten.
        rng = np.random.default_rng(8)
        x = rng.integers(0, 2, 100_000)
        y = np.r_[0, x[:-1]] ^ (rng.random(100_000) < 0.1)
        exact = 1 + 0.1 * np.log2(0.1) + 0.9 * np.log2(0.9)
        assert transfer_entropy(x, y, method="discrete") == pytest.approx(
            exact, abs=0.01
        )

    def test_discrete_information_by_hand(self):
        x = np.array([[0.0], [0], [1], [1]])
        nothing = np.zeros((4, 1))
        assert _discrete_information(x, x, nothing) == pytest.approx(1)
        assert _discrete_information(x, x, x) == pytest.approx(0)


class TestTransferEntropyTest:
    @pytest.mark.parametrize("lags", [1, range(1, 4)])
    def test_error_rate_with_autocorrelation(self, lags):
        rng = np.random.default_rng(9)
        trials = 80
        false = sum(
            transfer_entropy_test(
                autoregression(rng, 200, 0.9),
                autoregression(rng, 200, 0.9),
                lags,
                n_permutations=19,
                seed=t,
            )["p_value"]
            <= 0.05
            for t in range(trials)
        )
        assert false / trials < limit(trials)

    def test_the_reverse_link_does_not_count(self):
        rng = np.random.default_rng(10)
        trials = 60
        false = 0
        for t in range(trials):
            cause = autoregression(rng, 200, 0.7)
            effect = np.r_[0, cause[:-1]] + 0.5 * rng.standard_normal(200)
            out = transfer_entropy_test(effect, cause, n_permutations=19, seed=t)
            false += out["p_value"] <= 0.05
        assert false / trials < limit(trials)

    def test_finds_the_lag_of_a_squared_link(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal(500)
        y = np.r_[0, 0, x[:-2] ** 2] + 0.5 * rng.standard_normal(500)
        out = transfer_entropy_test(x, y, range(1, 4), n_permutations=99)
        assert out["best_lag"] == 2
        assert out["p_value"] == 0.01
        assert granger_causality(x, y)["p_value"] > 0.01

    def test_controls_remove_a_shared_driver(self):
        rng = np.random.default_rng(12)
        z = rng.standard_normal(600)
        x = np.r_[0, z[:-1]] + 0.5 * rng.standard_normal(600)
        y = np.r_[0, 0, z[:-2]] + 0.5 * rng.standard_normal(600)
        assert transfer_entropy_test(x, y)["p_value"] < 0.01
        assert transfer_entropy_test(x, y, [1, 2], controls=[z])["p_value"] > 0.05

    @pytest.mark.parametrize(
        "options",
        [
            {"lag": 0},
            {"history": 0},
            {"method": "x"},
            {"method": "discrete", "bins": 1},
        ],
    )
    def test_rejects(self, options):
        x = np.random.default_rng(13).random(100)
        with pytest.raises(ValueError):
            transfer_entropy(x, x, **options)
        with pytest.raises(ValueError, match="too few"):
            transfer_entropy(x[:10], x[:10])
