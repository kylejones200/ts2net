"""Structural decomposition checked on series whose components are known."""

import numpy as np
import pytest

pytest.importorskip("statsmodels")

from ts2net.bsts import BSTSSpec, decompose, features
from ts2net.bsts.decompose import seasonal_terms


def wander(level_std, error_std, n=1500, seed=0):
    r = np.random.default_rng(seed)
    return np.cumsum(r.normal(0, level_std, n)) + r.normal(0, error_std, n)


def seasonal(n=700, seed=1):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    daily = 4 * np.sin(2 * np.pi * t / 6) + np.cos(4 * np.pi * t / 6)
    weekly = 3 * np.sin(2 * np.pi * t / 42)
    return daily, weekly, 5 + daily + weekly + r.normal(0, 1, n)


@pytest.mark.parametrize("level_std, error_std", [(0.5, 2.0), (2.0, 0.5)])
@pytest.mark.parametrize("units", [1.0, 1000.0])
def test_variances_are_recovered_in_the_units_of_the_series(
    level_std, error_std, units
):
    d = decompose(units * wander(level_std, error_std) + 50 * units, BSTSSpec())
    assert d.level_variance == pytest.approx((units * level_std) ** 2, rel=0.35)
    assert d.error_variance == pytest.approx((units * error_std) ** 2, rel=0.35)


def test_innovations_are_white_with_unit_variance():
    d = decompose(wander(2.0, 0.5), BSTSSpec())
    z = d.innovations[np.isfinite(d.innovations)]
    assert len(z) == 1499
    assert abs(np.corrcoef(z[1:], z[:-1])[0, 1]) < 0.08
    assert np.var(z) == pytest.approx(1, abs=0.1)
    # The smoothed residual is not, which is why features() leaves it alone.
    assert np.corrcoef(d.residual[1:], d.residual[:-1])[0, 1] < -0.3


def test_slope_is_found_and_not_added_to_the_level():
    r = np.random.default_rng(2)
    x = 5 + 0.3 * np.arange(600) + r.normal(0, 1, 600)
    for level in (True, False):
        spec = BSTSSpec(level=level, trend=True, standardize_residual=False)
        d = decompose(x, spec)
        assert d.trend[300] == pytest.approx(0.3, abs=0.03)
        np.testing.assert_allclose(d.fitted, d.level)
        assert np.std(d.residual) == pytest.approx(1, abs=0.1)


def test_every_seasonal_period_is_fitted():
    daily, weekly, x = seasonal()
    d = decompose(x, BSTSSpec(level=False, seasonal_periods=[42, 6]))
    assert set(d.seasonals) == set(d.seasonal_variance) == {6, 42}
    assert np.sqrt(np.mean((d.seasonals[6] - daily) ** 2)) < 0.25
    assert np.sqrt(np.mean((d.seasonals[42] - weekly) ** 2)) < 0.25
    assert d.seasonal_strength == pytest.approx(13 / 14, abs=0.02)


def test_no_seasonal_strength_in_noise():
    x = np.random.default_rng(3).normal(size=600)
    assert (
        decompose(x, BSTSSpec(level=False, seasonal_periods=[12])).seasonal_strength
        < 0.1
    )


def test_nested_periods_share_no_frequency():
    assert seasonal_terms([168, 24], 12) == [
        {"period": 24, "harmonics": 12},
        {"period": 168, "harmonics": 6},
    ]
    assert seasonal_terms([7], 12) == [{"period": 7, "harmonics": 3}]
    with pytest.raises(ValueError):
        seasonal_terms([1], 12)


def test_fit_points_still_decomposes_the_whole_series():
    x = wander(0.5, 2.0, n=4000)
    d = decompose(x, BSTSSpec(fit_points=1500))
    assert len(d.level) == 4000
    assert d.error_variance == pytest.approx(4, rel=0.2)
    with pytest.raises(ValueError):
        decompose(x, BSTSSpec(fit_points=20, seasonal_periods=[24]))


@pytest.mark.parametrize(
    "x, spec",
    [
        (np.ones(100), BSTSSpec()),
        (np.arange(5.0), BSTSSpec()),
        (np.r_[np.nan, np.arange(50.0)], BSTSSpec()),
        (np.arange(30.0), BSTSSpec(seasonal_periods=[24])),
        (np.arange(30.0), BSTSSpec(robust=True)),
    ],
)
def test_what_cannot_be_done_raises(x, spec):
    with pytest.raises(ValueError):
        decompose(x, spec)
    with pytest.raises(ValueError):
        features(x, bsts=spec)


def test_features_of_a_right_and_a_wrong_model():
    x = wander(2.0, 0.5)
    right = features(x, methods=["hvg", "nvg", "transition"], bsts=BSTSSpec())
    wrong = features(x, methods=["hvg"], bsts=BSTSSpec(level=False))
    assert abs(right.structural_stats["innovation_lag1_autocorr"]) < 0.08
    assert wrong.structural_stats["innovation_lag1_autocorr"] > 0.8
    hvg = right.residual_network_stats["hvg"]
    assert hvg["avg_degree"] == pytest.approx(hvg["expected_avg_degree"], abs=0.05)
    assert set(right.residual_network_stats) == {"hvg", "nvg", "transition"}
    windows = features(x, methods=["hvg"], bsts=BSTSSpec(), window=300)
    assert windows.residual_network_stats["hvg"]["n_windows"] == 4
    with pytest.raises(ValueError):
        features(x, methods=["hgv"])
