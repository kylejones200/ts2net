"""
Structural decomposition of a series into level, trend, seasonal parts and noise.

The model is a linear Gaussian state space model fitted by maximum likelihood
with statsmodels. It is the model that Bayesian structural time series (BSTS)
puts priors on. There are no priors and no sampling here.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MAX_HARMONICS = 12


@dataclass
class BSTSSpec:
    """Specification for structural time series decomposition.

    Parameters
    ----------
    level : bool, default True
        Let the level wander as a random walk. If False it is fixed, or with
        ``trend`` moves only as the slope takes it.
    trend : bool, default False
        Add a slope, itself a random walk.
    seasonal_periods : list of int, optional
        Seasonal periods, such as ``[24, 168]`` for daily and weekly cycles in
        hourly data. All are fitted together.
    robust : bool, default False
        Not available. True raises an error.
    standardize_residual : bool, default True
        Scale ``residual`` to zero mean and unit variance. The variances
        reported are in the units of the series either way.
    harmonics : int, optional
        Most sine and cosine pairs per period, 12 by default. That is a full
        seasonal pattern for periods up to 24 and a smooth one for longer ones.
    fit_points : int, optional
        Estimate the variances on this many samples from the middle, then apply
        them to the whole series. Fitting takes most of the time, about 10
        seconds for 1,500 hourly samples with daily and weekly cycles.
    """

    level: bool = True
    trend: bool = False
    seasonal_periods: list[int] | None = None
    robust: bool = False
    standardize_residual: bool = True
    harmonics: int | None = None
    fit_points: int | None = None


@dataclass
class DecompositionResult:
    """Result of structural decomposition.

    Attributes
    ----------
    level : array
        Smoothed level. With a trend the level already contains its path.
    residual : array
        Observed minus fitted, standardized if the spec asks for it. Smoothing
        uses later samples too, so this is not white even if the model is right.
    fitted : array
        Level plus seasonal.
    trend : array, optional
        Smoothed slope, the change in level per sample.
    seasonal : array, optional
        Sum of the seasonal parts.
    level_variance, trend_variance : float
        Variance of the steps of the level and of the slope.
    seasonal_variance : dict, optional
        Variance of the steps of each seasonal part, by period.
    error_variance : float
        Variance of the observation noise.
    seasonals : dict, optional
        Each seasonal part, by period.
    seasonal_strength : float, optional
        ``max(0, 1 - var(R) / var(S + R))`` for seasonal S and residual R.
    innovations : array
        One-step-ahead forecast errors over their standard deviation, white with
        unit variance if the model is right. NaN while the states are not yet
        pinned down by data.
    """

    level: NDArray[np.float64]
    residual: NDArray[np.float64]
    fitted: NDArray[np.float64]
    trend: NDArray[np.float64] | None = None
    seasonal: NDArray[np.float64] | None = None
    level_variance: float = 0.0
    trend_variance: float | None = None
    seasonal_variance: dict[int, float] | None = None
    error_variance: float = 0.0
    seasonals: dict[int, NDArray[np.float64]] | None = None
    seasonal_strength: float | None = None
    innovations: NDArray[np.float64] | None = None


def estimate(model) -> NDArray[np.float64]:
    """Maximum likelihood parameters.

    A variance of exactly zero is common and can stop the line search early. A
    new start from there settles whether anything was left to gain.
    """
    params, best = None, -np.inf
    for _ in range(5):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = model.fit(params, method="lbfgs", disp=False, maxiter=500)
        gain = fit.llf - best
        if gain > 0:
            params, best = fit.params, fit.llf
        if fit.mle_retvals["converged"] or gain < 0.01:
            return params
    warnings.warn(
        "the structural model did not converge, treat its variances with care",
        RuntimeWarning,
        stacklevel=3,
    )
    return params


def seasonal_terms(periods: list[int], most: int) -> list[dict[str, int]]:
    """Harmonics for each period, shortest first, sharing no frequency.

    A weekly cycle holds the daily one as its seventh harmonic. Fitting it twice
    leaves the split between them undetermined, so the longer period stops short.
    """
    terms: list[dict[str, int]] = []
    for period in sorted(set(periods)):
        if period != int(period) or period < 2:
            raise ValueError(f"seasonal periods must be whole and >= 2, got {period}")
        count = 0
        for k in range(1, min(period // 2, most) + 1):
            if any(
                k * term["period"] % period == 0
                and k * term["period"] // period <= term["harmonics"]
                for term in terms
            ):
                break
            count = k
        if count == 0:
            raise ValueError(f"seasonal period {period} repeats a shorter one")
        terms.append({"period": int(period), "harmonics": count})
    return terms


def decompose(series: NDArray[np.float64], spec: BSTSSpec) -> DecompositionResult:
    """
    Decompose a series into structural components.

    Parameters
    ----------
    series : array
        Input time series
    spec : BSTSSpec
        Decomposition specification

    Returns
    -------
    DecompositionResult
        Components, residual, innovations and variance estimates

    Raises
    ------
    ImportError
        If statsmodels is not installed
    ValueError
        If the series is constant, or too short for the periods asked for
    """
    try:
        from statsmodels.tsa.statespace.structural import UnobservedComponents
    except ImportError as err:
        raise ImportError(
            "statsmodels required for BSTS decomposition. "
            "Install with: pip install ts2net[bsts]"
        ) from err

    if spec.robust:
        raise ValueError(
            "robust=True is not available. The model has Gaussian errors. "
            "Clip or remove outliers first."
        )
    series = np.asarray(series, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"series must be 1D, got shape {series.shape}")
    if len(series) < 10:
        raise ValueError(f"Series too short for decomposition: {len(series)} points")
    if not np.isfinite(series).all():
        raise ValueError("series contains NaN or infinity")
    scale = float(np.std(series))
    if scale <= 1e-12 * np.abs(series).max():
        raise ValueError("Constant series cannot be decomposed")

    terms = seasonal_terms(
        list(spec.seasonal_periods or []), spec.harmonics or MAX_HARMONICS
    )
    if terms and len(series) < 2 * terms[-1]["period"]:
        raise ValueError(
            f"period {terms[-1]['period']} needs at least two cycles, "
            f"got {len(series)} points"
        )

    kind = {
        (True, False): "local level",
        (True, True): "local linear trend",
        (False, True): "smooth trend",
        (False, False): "deterministic constant",
    }[(bool(spec.level), bool(spec.trend))]
    # Unit scale keeps the likelihood well conditioned. Undone below.
    centre = float(np.mean(series))
    scaled = (series - centre) / scale

    def model(y: NDArray[np.float64]):
        return UnobservedComponents(
            y,
            level=kind,
            freq_seasonal=terms or None,
            stochastic_freq_seasonal=[True] * len(terms) or None,
        )

    part = scaled
    if spec.fit_points is not None and spec.fit_points < len(series):
        least = max(10, 2 * terms[-1]["period"] if terms else 0)
        if spec.fit_points < least:
            raise ValueError(f"fit_points must be at least {least}")
        start = (len(series) - spec.fit_points) // 2
        part = scaled[start : start + spec.fit_points]
    fit = model(scaled).smooth(estimate(model(part)))

    level = centre + scale * fit.level.smoothed
    trend = scale * fit.trend.smoothed if spec.trend else None
    seasonals = None
    fitted = level.copy()
    if terms:
        parts = fit.freq_seasonal
        parts = parts if isinstance(parts, list) else [parts]
        seasonals = {
            term["period"]: scale * part.smoothed
            for term, part in zip(terms, parts, strict=True)
        }
        fitted = fitted + sum(seasonals.values())
    residual = series - fitted

    variances = dict(zip(fit.param_names, scale**2 * np.asarray(fit.params), strict=True))
    strength = seasonal = None
    if seasonals:
        seasonal = np.sum(list(seasonals.values()), axis=0)
        whole = np.var(seasonal + residual)
        strength = float(max(0.0, 1 - np.var(residual) / whole)) if whole > 0 else 0.0

    innovations = fit.filter_results.standardized_forecasts_error[0].copy()
    innovations[: max(int(fit.loglikelihood_burn), int(fit.nobs_diffuse))] = np.nan

    if spec.standardize_residual and np.std(residual) > 0:
        residual = (residual - np.mean(residual)) / np.std(residual)

    return DecompositionResult(
        level=level,
        residual=residual,
        fitted=fitted,
        trend=trend,
        seasonal=seasonal,
        level_variance=float(variances.get("sigma2.level", 0.0)),
        trend_variance=float(variances["sigma2.trend"]) if spec.trend else None,
        seasonal_variance={
            term["period"]: float(
                next(v for k, v in variances.items() if k.startswith(name(term)))
            )
            for term in terms
        }
        or None,
        error_variance=float(variances["sigma2.irregular"]),
        seasonals=seasonals,
        seasonal_strength=strength,
        innovations=innovations,
    )


def name(term: dict[str, int]) -> str:
    """Start of the statsmodels name for the variance of a seasonal term."""
    return f"sigma2.freq_seasonal_{term['period']}({term['harmonics']})"
