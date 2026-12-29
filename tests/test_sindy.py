"""SINDy fits against systems whose equations are known."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("ts2net_rs")

from ts2net.sindy import (  # noqa: E402
    SINDySpec,
    fit_sindy,
    sindy_coupling_network,
    sindy_jacobian_network,
)

LINEAR = SINDySpec(polynomial_degree=1)


def decay_and_growth(t, x0=1.0, y0=1.0):
    """x' = -2x, y' = y."""
    return np.column_stack([x0 * np.exp(-2 * t), y0 * np.exp(t)])


def lotka_volterra(t):
    return solve_ivp(
        lambda _, s: [s[0] * (1.1 - 0.4 * s[1]), s[1] * (0.1 * s[0] - 0.4)],
        (t[0], t[-1]),
        [10, 5],
        t_eval=t,
        rtol=1e-10,
        atol=1e-10,
    ).y.T


@pytest.fixture(scope="module")
def prey():
    t = np.linspace(0, 20, 4000)
    spec = SINDySpec(threshold=0.05, differentiation_order=4)
    x = lotka_volterra(t)
    return t, x, fit_sindy(x, t, feature_names=["x", "y"], spec=spec)


class TestFit:
    def test_recovers_lotka_volterra(self, prey):
        _, _, model = prey
        found = [
            {n: c for n, c in zip(model.feature_names, row, strict=True) if c != 0}
            for row in model.coefficients
        ]
        assert found[0] == pytest.approx({"x": 1.1, "x y": -0.4}, abs=1e-4)
        assert found[1] == pytest.approx({"y": -0.4, "x y": 0.1}, abs=1e-4)

    @pytest.mark.parametrize("origin", [0.0, 1.7e9])
    @pytest.mark.parametrize("spacing", ["even", "uneven"])
    def test_any_clock(self, origin, spacing):
        # Unix timestamps and uneven sampling used to give all zeros.
        t = np.linspace(0, 2, 400)
        if spacing == "uneven":
            t = np.sort(np.random.default_rng(0).uniform(0, 2, 400))
        model = fit_sindy(decay_and_growth(t), origin + t, spec=LINEAR)
        expected = [[0, -2, 0], [0, 0, 1]]
        np.testing.assert_allclose(model.coefficients, expected, atol=2e-3)

    def test_a_time_step_equals_its_times(self):
        t = np.arange(100) * 0.01
        x = decay_and_growth(t)
        a, b = fit_sindy(x, 0.01, spec=LINEAR), fit_sindy(x, t, spec=LINEAR)
        np.testing.assert_allclose(a.coefficients, b.coefficients)

    def test_several_trajectories(self):
        t1, t2 = np.linspace(0, 1, 100), np.linspace(0, 2, 150)
        x = [decay_and_growth(t1), decay_and_growth(t2, 2, 3)]
        model = fit_sindy(x, [t1, t2], spec=LINEAR)
        np.testing.assert_allclose(
            model.coefficients, [[0, -2, 0], [0, 0, 1]], atol=5e-3
        )
        with pytest.raises(ValueError, match="time arrays"):
            fit_sindy(x, [t1], spec=LINEAR)

    def test_measured_derivatives_are_used(self):
        t = np.linspace(0, 1, 50)
        x = decay_and_growth(t)
        model = fit_sindy(x, t, x_dot=3 * x, spec=LINEAR)
        np.testing.assert_allclose(
            model.coefficients, [[0, 3, 0], [0, 0, 3]], atol=1e-10
        )

    @pytest.mark.parametrize(
        "x,t,options,message",
        [
            (np.ones((5, 2)), np.arange(4), {}, "4 times for 5"),
            (np.ones((5, 2)), [0, 1, 1, 2, 3], {}, "increasing"),
            (np.full((5, 2), np.nan), 1.0, {}, "NaN"),
            (np.ones((2, 2)), 1.0, {}, "too few"),
            (np.ones((5, 2)), 1.0, {"feature_names": ["x"]}, "1 feature_names"),
            (np.ones((5, 2)), 1.0, {"x_dot": np.ones((4, 2))}, "shaped like"),
            ([], 1.0, {}, "non-empty"),
        ],
    )
    def test_rejects(self, x, t, options, message):
        with pytest.raises(ValueError, match=message):
            fit_sindy(x, t, **options)


class TestResult:
    def test_simulation_follows_the_data(self, prey):
        t, x, model = prey
        np.testing.assert_allclose(model.simulate(x[0], t), x, atol=1e-3)
        np.testing.assert_allclose(model.simulate(x[0], 1.7e9 + t), x, atol=1e-3)

    def test_simulation_reports_a_blow_up(self):
        t = np.linspace(0, 0.9, 500)
        x = (1 / (1 - t))[:, None]  # x' = x^2
        model = fit_sindy(x, t, spec=SINDySpec(polynomial_degree=2))
        with pytest.raises(RuntimeError, match="could not be integrated"):
            model.simulate([1.0], [0.0, 5.0])

    def test_jacobian_matches_differences(self, prey):
        _, x, model = prey
        step = 1e-6
        numeric = np.column_stack(
            [
                (model.predict(x[9] + d) - model.predict(x[9] - d))[0] / (2 * step)
                for d in step * np.eye(2)
            ]
        )
        np.testing.assert_allclose(model.jacobian(x[9]), numeric, atol=1e-6)
        assert np.isfinite(model.jacobian([0.0, 0.0])).all()

    def test_equations(self, prey):
        assert prey[2].equations()[0] == "(x)' = +1.100 x -0.400 x y"
        t = np.linspace(0, 1, 50)
        constant = fit_sindy((2 * t)[:, None], t, spec=LINEAR)
        assert constant.equations() == ["(x0)' = +2.000"]


class TestNetworks:
    def test_uncoupled_states_share_no_edge(self):
        t = np.linspace(0, 1, 100)
        model = fit_sindy(decay_and_growth(t), t, spec=LINEAR)
        graph = sindy_coupling_network(model, threshold=0.5)
        assert list(graph.nodes) == ["x0", "x1"]
        assert graph.number_of_edges() == 0

    def test_jacobian_edges_run_from_cause_to_effect(self, prey):
        # At (4, 2.75) x depends on y with -0.4 * 4, y on x with 0.1 * 2.75.
        graph = sindy_jacobian_network(prey[2], [4.0, 2.75])
        assert graph["y"]["x"]["weight"] == pytest.approx(-1.6, abs=1e-3)
        assert graph["x"]["y"]["weight"] == pytest.approx(0.275, abs=1e-3)
