"""Correlation tests, embedding statistics and regimes against known answers."""

import numpy as np
import pytest

import ts2net_rs
from ts2net.dynamic.regime import detect_regime_changes
from ts2net.stats import stats


def ar1(rng, n, phi):
    out = np.zeros(n + 200)
    noise = rng.standard_normal(n + 200)
    for i in range(1, len(out)):
        out[i] = phi * out[i - 1] + noise[i]
    return out[200:]


def lorenz(n, dt=0.01):
    state, out = np.array([1.0, 1.0, 1.0]), []

    def flow(s):
        x, y, z = s
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    for _ in range(n + 2000):
        k1 = flow(state)
        k2 = flow(state + dt / 2 * k1)
        k3 = flow(state + dt / 2 * k2)
        k4 = flow(state + dt * k3)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(state[0])
    return np.array(out[2000:])


def henon(n):
    x, y, out = 0.1, 0.1, []
    for _ in range(n + 500):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        out.append(x)
    return np.array(out[500:])


class TestCorrelation:
    def test_fisher_interval(self):
        # atanh(0.5) = 0.549306, half-width 1.959964 / sqrt(100)
        low, high = stats.fisher_z_ci(0.5, 103)
        assert low == pytest.approx(np.tanh(0.549306 - 0.1959964), abs=1e-6)
        assert high == pytest.approx(np.tanh(0.549306 + 0.1959964), abs=1e-6)

    def test_t_pvalue_matches_scipy(self):
        from scipy.stats import pearsonr

        x, y = np.random.default_rng(0).standard_normal((2, 40))
        r, p = pearsonr(x, y)
        assert stats.corr_t_pvalue(r, 40) == pytest.approx(p)

    @pytest.mark.parametrize("phi", [0.0, 0.9])
    def test_false_alarms_with_autocorrelation(self, phi):
        rng = np.random.default_rng(1)
        hits = sum(
            stats.corr_sig(ar1(rng, 300, phi), ar1(rng, 300, phi)).sig
            for _ in range(400)
        )
        assert hits / 400 < 0.10

    def test_assuming_independence_does_not_hold_up(self):
        rng = np.random.default_rng(1)
        hits = sum(
            stats.corr_sig(
                ar1(rng, 300, 0.9), ar1(rng, 300, 0.9), autocorrelated=False
            ).sig
            for _ in range(200)
        )
        assert hits / 200 > 0.35

    def test_lag_direction_and_sign(self):
        z = np.random.default_rng(2).standard_normal(500)
        found = stats.ccf_sig(-z[:-3], z[3:], max_lag=10)
        assert found.sig and found.r < -0.99
        # x[t] = -z[t] and y[t] = z[t + 3], so x follows y by three samples
        assert found.lag == 3

    def test_searching_lags_does_not_raise_false_alarms(self):
        rng = np.random.default_rng(3)
        hits = sum(
            stats.ccf_sig(*rng.standard_normal((2, 200)), max_lag=20).sig
            for _ in range(300)
        )
        assert hits / 300 < 0.09

    def test_partial_correlation_removes_a_common_driver(self):
        rng = np.random.default_rng(4)
        z = rng.standard_normal(2000)
        data = np.vstack([z + rng.standard_normal(2000) for _ in range(2)] + [z])
        partial = stats.partial_corr(data)
        assert np.corrcoef(data)[0, 1] > 0.4
        assert abs(partial[0, 1]) < 0.06
        linked = stats.partial_corr_sig(partial, 2000, alpha=0.001)
        assert linked[0, 2] and linked[1, 2] and not linked[0, 1]

    def test_benjamini_hochberg(self):
        p = np.array([[0.01, 0.04], [0.03, 0.5]])
        # Limits 0.0125, 0.025, 0.0375, 0.05 for the ranked values
        assert stats.fdr_bh(p).tolist() == [[True, False], [False, False]]


class TestEmbedding:
    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
    @pytest.mark.parametrize("module", [stats, ts2net_rs])
    def test_units_do_not_matter(self, module, scale):
        x = henon(600)
        plain = module.false_nearest_neighbors(x, 5, 1, 10.0, 2.0)
        scaled = module.false_nearest_neighbors(x * scale, 5, 1, 10.0, 2.0)
        np.testing.assert_allclose(scaled, plain, atol=1e-12)
        for a, b in zip(
            module.cao_e1_e2(x * scale, 5, 1), module.cao_e1_e2(x, 5, 1), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-6)

    def test_python_and_rust_agree(self):
        x = henon(500)
        np.testing.assert_allclose(
            stats.false_nearest_neighbors(x, 5, 1, 10.0, 2.0),
            ts2net_rs.false_nearest_neighbors(x, 5, 1, 10.0, 2.0),
        )

    def test_known_dimensions(self):
        def smallest(x, delay):
            false = np.asarray(
                ts2net_rs.false_nearest_neighbors(x, 6, delay, 10.0, 2.0)
            )
            return int(np.argmax(false < 0.01)) + 1

        assert smallest(henon(2000), 1) == 2
        assert smallest(lorenz(5000), 17) == 3

    def test_noise_never_embeds(self):
        x = np.random.default_rng(5).standard_normal(1500)
        assert min(ts2net_rs.false_nearest_neighbors(x, 6, 1, 10.0, 2.0)) > 0.05

    def test_unknown_metric_is_refused(self):
        points = np.random.default_rng(0).standard_normal((20, 2))
        with pytest.raises(ValueError, match="metric"):
            ts2net_rs.recurrence_edges(points, k=2, metric="cosine")


class TestRecurrenceQuantification:
    def test_lines_by_hand(self):
        # One diagonal of 4 above the main one, and its mirror image
        matrix = np.eye(6)
        for i in range(4):
            matrix[i, i + 2] = matrix[i + 2, i] = 1
        found = stats.rqa_full(matrix)
        assert found["RR"] == pytest.approx(8 / 30)
        assert found["DET"] == 1.0
        assert found["L"] == 4.0

    def test_permutation_entropy_limits(self):
        assert stats.permutation_entropy(np.arange(50.0)) == pytest.approx(0.0)
        noise = np.random.default_rng(0).standard_normal(20_000)
        assert stats.permutation_entropy(noise) == pytest.approx(1.0, abs=0.001)


class TestRegimes:
    @pytest.mark.parametrize("method", ["zscore", "cusum"])
    def test_noise_rarely_breaks(self, method):
        rng = np.random.default_rng(6)
        hits = sum(
            len(detect_regime_changes(rng.standard_normal(60), method)["break_indices"])
            > 0
            for _ in range(400)
        )
        assert hits / 400 < 0.09

    def test_shifts_are_located(self):
        rng = np.random.default_rng(7)
        near = 0
        for _ in range(100):
            values = rng.standard_normal(80)
            values[40:] += 4
            breaks = detect_regime_changes(values, "cusum")["break_indices"]
            near += len(breaks) > 0 and np.min(np.abs(np.asarray(breaks) - 40)) <= 2
        assert near >= 90

    def test_exact_steps(self):
        values = np.repeat([1.0, 5.0, 1.0], 20)
        assert detect_regime_changes(values, "cusum")["segments"] == [0, 20, 40, 60]


class TestMoran:
    @staticmethod
    def chain(n):
        weights = np.zeros((n, n))
        for i in range(n - 1):
            weights[i, i + 1] = weights[i + 1, i] = 1
        return weights

    def test_alternating_values(self):
        value, z = ts2net_rs.moran_i(np.array([1.0, -1.0] * 10), self.chain(20))
        assert value == pytest.approx(-1.0)
        assert z < -3

    def test_z_is_standard_normal_without_pattern(self):
        rng = np.random.default_rng(8)
        weights = self.chain(40)
        z = [
            ts2net_rs.moran_i(rng.standard_normal(40), weights)[1] for _ in range(4000)
        ]
        assert np.std(z) == pytest.approx(1, abs=0.05)
        assert np.mean(z) == pytest.approx(0, abs=0.06)

    def test_too_many_neighbours(self):
        from ts2net.core.spatial import knn_weights

        with pytest.raises(ValueError, match="k must be"):
            knn_weights(np.random.default_rng(0).random((5, 2)), 5)
