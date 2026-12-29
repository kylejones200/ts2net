"""
Sparse identification of nonlinear dynamics.

Estimates derivatives by finite differences, builds a polynomial library of the
states and keeps the few terms that explain the derivatives, by sequentially
thresholded least squares (Brunton, Proctor and Kutz 2016). The fit runs in the
Rust core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass
class SINDySpec:
    """
    Settings of a SINDy fit.

    Attributes
    ----------
    polynomial_degree : int
        Highest total degree of a term.
    threshold : float
        Terms with a smaller coefficient are dropped. It has the units of the
        coefficients, so scale states of very different size first.
    alpha : float
        Ridge penalty while terms are being chosen. The final coefficients are
        refitted without it.
    differentiation_order : int
        Order of accuracy of the finite differences.
    """

    polynomial_degree: int = 3
    threshold: float = 0.1
    alpha: float = 0.05
    differentiation_order: int = 2


@dataclass
class SINDyResult:
    """
    Outcome of :func:`fit_sindy`.

    Attributes
    ----------
    coefficients : array (n_states, n_terms)
        Row ``i`` is the right-hand side of the equation for state ``i``.
    feature_names : list of str
        One name per term, such as ``"x y^2"``.
    state_names : list of str
    t : array, float or list of arrays
        Sample times as passed to the fit.
    spec : SINDySpec
    """

    coefficients: NDArray[np.float64]
    feature_names: list[str]
    state_names: list[str]
    t: NDArray[np.float64] | float | list[NDArray[np.float64]] | None = None
    spec: SINDySpec = field(default_factory=SINDySpec)

    @property
    def exponents(self) -> NDArray[np.int64]:
        """Power of each state in each term, ``(n_terms, n_states)``."""
        n = len(self.state_names)
        rows = [
            np.bincount(np.array(chosen, dtype=np.int64), minlength=n)
            for degree in range(self.spec.polynomial_degree + 1)
            for chosen in combinations_with_replacement(range(n), degree)
        ]
        return np.array(rows, dtype=np.int64)

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Time derivatives the model gives for states ``X``, one row each."""
        states = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if states.shape[1] != len(self.state_names):
            raise ValueError(
                f"X has {states.shape[1]} columns for {len(self.state_names)} states"
            )
        terms = np.prod(states[:, None, :] ** self.exponents[None], axis=2)
        return terms @ self.coefficients.T

    def jacobian(self, x: ArrayLike) -> NDArray[np.float64]:
        """Derivative of equation ``i`` with respect to state ``j`` at ``x``."""
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(self.state_names)
        if len(x) != n:
            raise ValueError(f"x has {len(x)} values for {n} states")
        power = self.exponents
        out = np.empty((n, n))
        for j in range(n):
            lowered = power.copy()
            lowered[:, j] = np.maximum(power[:, j] - 1, 0)
            out[:, j] = self.coefficients @ (power[:, j] * np.prod(x**lowered, axis=1))
        return out

    def equations(self) -> list[str]:
        """The fitted equations as text, one per state."""
        lines = []
        for state, row in zip(self.state_names, self.coefficients, strict=True):
            terms = [
                f"{c:+.3f}" if name == "1" else f"{c:+.3f} {name}"
                for c, name in zip(row, self.feature_names, strict=True)
                if abs(c) >= 1e-8
            ]
            lines.append(f"({state})' = {' '.join(terms) or '0'}")
        return lines

    def simulate(self, x0: ArrayLike, t: ArrayLike) -> NDArray[np.float64]:
        """
        Integrate the model from ``x0`` and return the states at times ``t``.

        Raises ``RuntimeError`` if the solution blows up before the last time,
        which polynomial models can do outside the range they were fitted on.
        """
        from scipy.integrate import solve_ivp

        x0 = np.asarray(x0, dtype=np.float64).ravel()
        t = np.asarray(t, dtype=np.float64).ravel()
        if len(x0) != len(self.state_names):
            raise ValueError(
                f"x0 has {len(x0)} values for {len(self.state_names)} states"
            )
        if len(t) < 2 or not (np.diff(t) > 0).all():
            raise ValueError("t must hold at least two increasing times")
        # The model does not depend on time itself, so count from zero. Large
        # timestamps would leave the solver no digits to step with.
        clock = t - t[0]
        with np.errstate(over="ignore", invalid="ignore"):
            solution = solve_ivp(
                lambda _, x: self.predict(x)[0],
                (0.0, clock[-1]),
                x0,
                method="LSODA",
                t_eval=clock,
                rtol=1e-9,
                atol=1e-9,
            )
        if not solution.success or not np.isfinite(solution.y).all():
            raise RuntimeError(f"the model could not be integrated, {solution.message}")
        return solution.y.T


def _trajectory(x: ArrayLike, name: str) -> NDArray[np.float64]:
    out = np.asarray(x, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return np.ascontiguousarray(out)


def _times(t: ArrayLike, n: int, order: int) -> NDArray[np.float64]:
    if np.ndim(t) == 0:
        step = float(t)  # type: ignore[arg-type]
        out = np.arange(n) * step
    else:
        out = np.asarray(t, dtype=np.float64).ravel()
    if len(out) != n:
        raise ValueError(f"{len(out)} times for {n} samples")
    if n < order + 1:
        raise ValueError(f"{n} samples are too few for differences of order {order}")
    if not (np.diff(out) > 0).all():
        raise ValueError("times must be finite and strictly increasing")
    return np.ascontiguousarray(out)


def fit_sindy(
    X: ArrayLike | list[ArrayLike],
    t: ArrayLike | float | list[ArrayLike],
    *,
    x_dot: ArrayLike | list[ArrayLike] | None = None,
    feature_names: list[str] | None = None,
    spec: SINDySpec | None = None,
) -> SINDyResult:
    """
    Fit sparse polynomial differential equations to observed states.

    Parameters
    ----------
    X : array (n_time, n_states) or list of such arrays
        One trajectory, or several of the same system.
    t : array (n_time,), float, or list of arrays
        Sample times, evenly spaced or not, or the time step. A list of
        trajectories needs a list of times or one time step for all.
    x_dot : array or list of arrays, optional
        Measured derivatives, shaped like ``X``. Estimated from ``X`` if absent.
    feature_names : list of str, optional
        State names, by default ``x0``, ``x1`` and so on.
    spec : SINDySpec, optional

    Notes
    -----
    A short record can leave several sets of terms fitting almost equally well.
    Ten seconds of the Lorenz system, for example, yield a wrong second equation
    and twenty the right one. Refit on parts of the record, and trust only the
    terms that stay.

    Finite differences amplify noise by about one over the time step. Smooth
    noisy data first, or pass ``x_dot`` from a better estimator.

    References
    ----------
    Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). *PNAS*, 113(15),
    3932-3937. https://doi.org/10.1073/pnas.1517384113
    """
    try:
        import ts2net_rs
    except ImportError as exc:
        raise ImportError("fit_sindy needs the compiled ts2net_rs extension") from exc

    spec = spec or SINDySpec()
    if spec.polynomial_degree < 0:
        raise ValueError("polynomial_degree must not be negative")
    if spec.differentiation_order < 1:
        raise ValueError("differentiation_order must be at least 1")

    several = isinstance(X, list) and np.ndim(X[0] if X else 0) > 0
    if isinstance(X, list) and not X:
        raise ValueError("X must be a non-empty list of trajectories")
    paths = [_trajectory(x, "X") for x in (X if several else [X])]  # type: ignore[union-attr,list-item]
    n_states = paths[0].shape[1]
    if any(p.shape[1] != n_states for p in paths):
        raise ValueError("every trajectory must have the same number of states")

    order = spec.differentiation_order
    if several and np.ndim(t[0] if isinstance(t, list) and t else 0) == 0:
        if np.ndim(t) != 0:
            raise ValueError("several trajectories need a list of time arrays")
        clocks = [t] * len(paths)
    else:
        clocks = list(t) if several else [t]  # type: ignore[arg-type]
    if len(clocks) != len(paths):
        raise ValueError(f"{len(clocks)} time arrays for {len(paths)} trajectories")
    times = [
        _times(c, len(p), order)  # type: ignore[arg-type]
        for c, p in zip(clocks, paths, strict=True)
    ]

    slopes = None
    if x_dot is not None:
        given = x_dot if several else [x_dot]
        slopes = [_trajectory(d, "x_dot") for d in given]  # type: ignore[union-attr]
        if [d.shape for d in slopes] != [p.shape for p in paths]:
            raise ValueError("x_dot must be shaped like X")

    names = list(feature_names or (f"x{i}" for i in range(n_states)))
    if len(names) != n_states:
        raise ValueError(f"{len(names)} feature_names for {n_states} states")

    coefficients, terms = ts2net_rs.fit_sindy_rust_multi(
        paths,
        times,
        names,
        polynomial_degree=int(spec.polynomial_degree),
        threshold=float(spec.threshold),
        alpha=float(spec.alpha),
        differentiation_order=int(order),
        x_dot_list=slopes,
    )
    return SINDyResult(
        coefficients=np.asarray(coefficients),
        feature_names=list(terms),
        state_names=names,
        t=times if several else times[0] if np.ndim(t) else float(t),  # type: ignore[arg-type]
        spec=spec,
    )
