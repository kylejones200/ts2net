"""
Soft-DTW and matrix-profile similarity distances.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._validation import validate_positive_int


def _znorm_subsequences(x: NDArray[np.float64], subseq_len: int) -> NDArray[np.float64]:
    n_windows = len(x) - subseq_len + 1
    out = np.empty((n_windows, subseq_len), dtype=np.float64)
    for i in range(n_windows):
        seg = x[i : i + subseq_len]
        std = seg.std()
        out[i] = (seg - seg.mean()) / std if std > 1e-12 else seg - seg.mean()
    return out


def matrix_profile_distance(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    subseq_len: int = 10,
) -> float:
    """
    Mean minimum z-normalized subsequence distance (matrix-profile style).

    For each subsequence in ``x``, finds the closest subsequence in ``y`` and
    returns the average min distance. Lower values indicate stronger shape
    similarity.

    Parameters
    ----------
    x, y : array (n,)
        Input series.
    subseq_len : int
        Subsequence / motif length.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    subseq_len = validate_positive_int("subseq_len", subseq_len)

    if len(x) < subseq_len or len(y) < subseq_len:
        raise ValueError(f"series must have at least subseq_len={subseq_len} points")

    Sx = _znorm_subsequences(x, subseq_len)
    Sy = _znorm_subsequences(y, subseq_len)
    mins = [float(np.linalg.norm(sx - Sy, axis=1).min()) for sx in Sx]
    return float(np.mean(mins))


def matrix_profile_distance_matrix(
    X: NDArray[np.float64],
    subseq_len: int = 10,
) -> NDArray[np.float64]:
    """Pairwise matrix-profile distances, the mean of both directions."""
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    n = X.shape[0]
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = (
                matrix_profile_distance(X[i], X[j], subseq_len=subseq_len)
                + matrix_profile_distance(X[j], X[i], subseq_len=subseq_len)
            ) / 2
            D[i, j] = D[j, i] = d
    return D


def _soft_dtw(x: NDArray[np.float64], y: NDArray[np.float64], gamma: float) -> float:
    """Soft-DTW value of Cuturi and Blondel (2017), which can be negative."""
    cost = (x[:, None] - y[None, :]) ** 2
    n, m = cost.shape
    # By anti-diagonals, so each one is a single array operation.
    before = np.full(n + 1, np.inf)
    before[0] = 0.0
    last = np.full(n + 1, np.inf)
    for s in range(2, n + m + 1):
        now = np.full(n + 1, np.inf)
        i = np.arange(max(1, s - m), min(n, s - 1) + 1)
        paths = -np.stack([last[i - 1], last[i], before[i - 1]]) / gamma
        best = paths.max(axis=0)
        soft = best + np.log(np.exp(paths - best).sum(axis=0))
        now[i] = cost[i - 1, s - i - 1] - gamma * soft
        before, last = last, now
    return float(last[n])


def soft_dtw_distance(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    gamma: float = 1.0,
) -> float:
    """
    Soft-DTW divergence between two series.

    Soft-DTW itself can be negative, and a series is not at zero from itself.
    The divergence of Blondel, Mensch and Vert (2021) takes off half the value of
    each series with itself. It is zero for equal series and positive otherwise.

    Parameters
    ----------
    gamma : float
        Smoothing, in squared units of the series. Near zero the divergence
        approaches the squared DTW distance.
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    own = _soft_dtw(x, x, gamma) + _soft_dtw(y, y, gamma)
    return max(0.0, _soft_dtw(x, y, gamma) - own / 2)


def soft_dtw_distance_matrix(
    X: NDArray[np.float64],
    gamma: float = 1.0,
) -> NDArray[np.float64]:
    """Pairwise soft-DTW distance matrix."""
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    n = X.shape[0]
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = soft_dtw_distance(X[i], X[j], gamma=gamma)
            D[i, j] = D[j, i] = d
    return D
