"""
Core distance metrics for time series analysis.

This module implements various distance metrics for comparing time series,
including correlation-based, dynamic time warping, and information-theoretic measures.
"""

import numpy as np
from typing import Optional, Union, Tuple, List, Dict, Any, Callable
from scipy import stats
from scipy.spatial.distance import squareform, pdist
from scipy.signal import correlate

# DTW backend — imported from the canonical module so there is one source of truth
from .dtw import cdist_dtw as _cdist_dtw_fn

try:
    import minepy
except ImportError:
    minepy = None


def tsdist_cor(
    X: np.ndarray, method: str = "pearson", absolute: bool = False
) -> np.ndarray:
    """
    Compute distance matrix using correlation as a distance measure.

    Args:
        X: Input time series array of shape (n_series, n_timesteps)
        method: Correlation method ('pearson', 'spearman' or 'kendall')
        absolute: If True, use absolute value of correlation

    Returns:
        Distance matrix of shape (n_series, n_series)
    """
    if method == "pearson":
        corr = np.corrcoef(X)
    elif method == "spearman":
        corr = np.corrcoef(stats.rankdata(X, axis=1))
    elif method == "kendall":
        corr = np.eye(len(X))
        for i in range(len(X)):
            for j in range(i + 1, len(X)):
                corr[i, j] = corr[j, i] = stats.kendalltau(X[i], X[j])[0]
    else:
        raise ValueError(f"Unsupported correlation method: {method}")

    if absolute:
        corr = np.abs(corr)

    # Convert correlation to distance (0-2 range)
    return np.sqrt(np.maximum(2 * (1 - corr), 0))


def tsdist_ccf(X: np.ndarray, max_lag: int = 10) -> np.ndarray:
    """
    Compute distance matrix using maximum cross-correlation.

    Args:
        X: Input time series array of shape (n_series, n_timesteps)
        max_lag: Maximum lag to consider for cross-correlation

    Returns:
        Distance matrix of shape (n_series, n_series)
    """
    n = len(X)
    D = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            x, y = X[i], X[j]
            ccf = correlate(x - x.mean(), y - y.mean(), mode="full")
            lags = np.arange(-(len(x) - 1), len(x))
            mask = (lags >= -max_lag) & (lags <= max_lag)
            max_r = np.max(np.abs(ccf[mask])) / (np.std(x) * np.std(y) * len(x))
            D[i, j] = D[j, i] = np.sqrt(max(2 * (1 - max_r), 0))

    return D


def tsdist_dtw(X: np.ndarray, band: Optional[int] = None) -> np.ndarray:
    """
    Pairwise DTW distance matrix.

    Args:
        X: Input time series array of shape (n_series, n_timesteps)
        band: Sakoe-Chiba bandwidth; None = unconstrained (Rust backend only)

    Returns:
        Symmetric distance matrix of shape (n_series, n_series)

    Notes:
        Backend priority: Rust (ts2net_rs) → tslearn → pure Python.
        Check ``ts2net.distances.dtw._BACKEND`` to see which is active.
    """
    return _cdist_dtw_fn(np.asarray(X, dtype=np.float64), band=band)


def _entropy_from_counts(c: np.ndarray) -> float:
    """Calculate entropy from count array."""
    p = c / np.sum(c)
    return -np.sum(p * np.log2(p + 1e-10))


def tsdist_nmi(x: np.ndarray, y: np.ndarray, bins: int = 32) -> float:
    """
    Compute normalized mutual information between two time series.

    Args:
        x, y: Input time series
        bins: Number of bins for discretization

    Returns:
        Normalized mutual information distance (0-1 range)
    """
    c_xy = np.histogram2d(x, y, bins=bins)[0]
    c_x = np.sum(c_xy, axis=1)
    c_y = np.sum(c_xy, axis=0)

    hx = _entropy_from_counts(c_x)
    hy = _entropy_from_counts(c_y)
    hxy = _entropy_from_counts(c_xy)

    # Normalized mutual information
    nmi = 2 * (hx + hy - hxy) / (hx + hy)
    return 1 - nmi  # Convert to distance


def tsdist_voi(x: np.ndarray, y: np.ndarray, bins: int = 32) -> float:
    """
    Compute variation of information between two time series.

    Args:
        x, y: Input time series
        bins: Number of bins for discretization

    Returns:
        Variation of information distance
    """
    c_xy = np.histogram2d(x, y, bins=bins)[0]
    c_x = np.sum(c_xy, axis=1)
    c_y = np.sum(c_xy, axis=0)

    hx  = _entropy_from_counts(c_x)
    hy  = _entropy_from_counts(c_y)
    hxy = _entropy_from_counts(c_xy)

    # VI(X;Y) = H(X|Y) + H(Y|X)
    #         = [H(X,Y) - H(Y)] + [H(X,Y) - H(X)]
    #         = 2·H(X,Y) - H(X) - H(Y)   ≥ 0 always
    # The previous formula hx + hy - 2*hxy was the negation — mathematically wrong.
    return max(0.0, 2 * hxy - hx - hy)


def tsdist_mic(x: np.ndarray, y: np.ndarray) -> float:
    """
    Maximal Information Coefficient (MIC) distance between two time series.

    Returns ``1 - MIC(x, y)`` so that 0 means identical dependence and
    1 means independence (same convention as ``tsdist_nmi``).

    Requires the ``minepy`` package (``pip install minepy``).  Unlike MIC,
    NMI is **not** a valid substitute — they measure different things and
    return different values.  An ``ImportError`` is raised rather than
    silently returning a different metric.

    Args:
        x, y: Input time series of equal length.

    Returns:
        MIC distance in [0, 1].

    Raises:
        ImportError: If ``minepy`` is not installed.
    """
    if minepy is None:
        raise ImportError(
            "tsdist_mic requires the 'minepy' package. "
            "Install it with: pip install minepy\n"
            "Note: minepy does not currently build on Python 3.12+. "
            "Consider tsdist_nmi() as an alternative information-theoretic distance."
        )
    mic = minepy.MINE()
    mic.compute_score(x, y)
    return 1.0 - mic.mic()


def tsdist_vr(
    t1: np.ndarray, t2: np.ndarray, tau: float = 1.0, T: Optional[float] = None
) -> float:
    """
    Compute Van Rossum distance between two spike trains.

    Args:
        t1, t2: Arrays of spike times
        tau: Time constant for exponential kernel
        T: End of the observation (if None, the traces run out in full)

    Returns:
        Van Rossum distance, 1 for a single spike against none
    """
    a, b = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)

    def overlap(p: np.ndarray, q: np.ndarray) -> float:
        # Integral of the product of the two traces up to T, over tau / 2
        gap = np.abs(p[:, None] - q[None, :])
        shared = np.exp(-gap / tau)
        if T is not None:
            shared = shared - np.exp(-(2 * T - p[:, None] - q[None, :]) / tau)
        return float(shared.sum())

    if T is not None:
        a, b = a[a <= T], b[b <= T]
    return float(np.sqrt(max(overlap(a, a) + overlap(b, b) - 2 * overlap(a, b), 0.0)))


def dist_percentile(D: np.ndarray, q: float) -> float:
    """
    Compute a percentile of the upper triangle of a distance matrix.

    Args:
        D: Distance matrix
        q: Percentile (0-100)

    Returns:
        The q-th percentile of the upper triangle values
    """
    return np.percentile(D[np.triu_indices_from(D, k=1)], q)


def dist_matrix_normalize(D: np.ndarray, kind: str = "minmax") -> np.ndarray:
    """
    Normalize a distance matrix.

    Args:
        D: Input distance matrix
        kind: Normalization method ('minmax' or 'zscore')

    Returns:
        Normalized distance matrix
    """
    if kind == "minmax":
        D_min, D_max = D.min(), D.max()
        if D_max > D_min:
            return (D - D_min) / (D_max - D_min)
        else:
            return np.zeros_like(D)
    elif kind == "zscore":
        D_mean, D_std = D.mean(), D.std()
        if D_std > 0:
            return (D - D_mean) / D_std
        else:
            return np.zeros_like(D)
    else:
        raise ValueError(f"Unknown normalization kind: {kind}")


# Wrapper functions for compatibility with main __init__.py imports
def dtw_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute DTW distance between two time series.
    
    Args:
        x, y: Input time series
        
    Returns:
        DTW distance
    """
    X = np.array([x, y])
    D = tsdist_dtw(X)
    return D[0, 1]


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute Euclidean distance between two time series.
    
    Args:
        x, y: Input time series
        
    Returns:
        Euclidean distance
    """
    return np.linalg.norm(x - y)


def correlation_distance(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """
    Compute correlation-based distance between two time series.
    
    Args:
        x, y: Input time series
        method: Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        Correlation distance, sqrt(2 (1 - |correlation|))
    """
    X = np.array([x, y])
    D = tsdist_cor(X, method=method, absolute=True)
    return D[0, 1]
