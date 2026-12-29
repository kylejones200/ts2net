"""
Statistics for time series and networks.

Correlation tests that allow for autocorrelation, surrogate series, embedding
criteria, recurrence quantification and motif scores.
"""

from __future__ import annotations

import math
from typing import Tuple

import networkx as nx
import numpy as np
import scipy.stats as st

from ..core.stats_summary import CCFResult, CorrSigResult

# Try to import Rust functions, fall back to Python if not available
try:
    from ..core.core_rust import (
        fnn as _fnn_rs,
        cao as _cao_rs,
        iaaft as _iaaft_rs,
        iaaft_legacy as _iaaft_legacy_rs,
        corr_perm as _corr_perm_rs,
    )
except ImportError:
    # Rust functions not available, will use Python fallbacks
    _fnn_rs = None
    _cao_rs = None
    _iaaft_rs = None
    _iaaft_legacy_rs = None
    _corr_perm_rs = None


def _pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) != len(y):
        raise ValueError(f"series must have the same length, got {len(x)}, {len(y)}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("series must be finite")
    return x, y


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation, 0 if either series is constant."""
    x, y = x - x.mean(), y - y.mean()
    size = math.sqrt(float(x @ x) * float(y @ y))
    return float(np.clip(x @ y / size, -1, 1)) if size > 0 else 0.0


def _autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation at lags 1 to ``max_lag``."""
    n = len(x)
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x, 2 * n)) ** 2
    acov = np.fft.irfft(power)[: max_lag + 1] / (n - np.arange(max_lag + 1))
    return acov[1:] / acov[0] if acov[0] > 0 else np.zeros(max_lag)


def effective_sample_size(x: np.ndarray, y: np.ndarray) -> float:
    """
    Number of independent pairs that carry as much about a correlation.

    Two series that each wander slowly correlate by chance far more than
    independent samples do. Bartlett's variance for that chance correlation, in the
    form of Pyper & Peterman (1998), gives
    ``1 / n_eff = 1/n + 2/n * sum((1 - j/n) * rx(j) * ry(j))`` over lags up to
    ``n / 5``. The result lies between 3 and ``n``.
    """
    x, y = _pair(x, y)
    n = len(x)
    lags = np.arange(1, n // 5 + 1)
    product = _autocorrelation(x, len(lags)) * _autocorrelation(y, len(lags))
    inflation = 1 + 2 * float(np.sum((1 - lags / n) * product))
    return float(np.clip(n / inflation, 3, n)) if inflation > 0 else float(n)


def corr_t_pvalue(r: float, n: float) -> float:
    """Two-sided p-value of a correlation from ``n`` independent pairs."""
    if n <= 2:
        return 1.0
    if abs(r) >= 1:
        return 0.0
    return float(2 * st.t.sf(abs(r) * math.sqrt((n - 2) / (1 - r * r)), n - 2))


def corr_perm_pvalue(
    x: np.ndarray, y: np.ndarray, n_perm: int = 1000, rng=None
) -> float:
    """
    Two-sided permutation p-value of a correlation.

    Shuffling assumes independent samples. For autocorrelated series the p-value is
    far too small, use :func:`corr_sig`.
    """
    x, y = _pair(x, y)
    if _corr_perm_rs is not None:
        return _corr_perm_rs(x, y, n_perm, 3363 if rng is None else int(rng))
    rng = np.random.default_rng(rng)
    seen = abs(_corr(x, y))
    hits = sum(abs(_corr(x, rng.permutation(y))) >= seen for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def fisher_z_ci(r: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    """Fisher interval for a correlation from ``n`` independent pairs."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if n <= 3:
        raise ValueError(f"n must be above 3, got {n}")
    if abs(r) >= 1:
        return float(r), float(r)
    half = st.norm.isf(alpha / 2) / math.sqrt(n - 3)
    z = math.atanh(r)
    return math.tanh(z - half), math.tanh(z + half)


def corr_sig(
    x: np.ndarray, y: np.ndarray, alpha: float = 0.05, *, autocorrelated: bool = True
) -> CorrSigResult:
    """
    Correlation of two series with its interval.

    The interval uses :func:`effective_sample_size`, reported as ``n``. Pass
    ``autocorrelated=False`` for samples known to be independent.
    """
    x, y = _pair(x, y)
    n = effective_sample_size(x, y) if autocorrelated else len(x)
    r = _corr(x, y)
    low, high = fisher_z_ci(r, n, alpha) if n > 3 else (-1.0, 1.0)
    return CorrSigResult(r=r, n=n, ci=(low, high), alpha=alpha, sig=low > 0 or high < 0)


def _lagged(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    return (x[lag:], y[: n - lag]) if lag >= 0 else (x[: n + lag], y[-lag:])


def _strongest(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[float, int]:
    if not 0 <= max_lag <= len(x) - 4:
        raise ValueError(f"max_lag must lie in [0, {len(x) - 4}], got {max_lag}")
    # Lag 0 first and then outwards, so a tie goes to the shorter lag.
    lags = sorted(range(-max_lag, max_lag + 1), key=abs)
    found = [(_corr(*_lagged(x, y, lag)), lag) for lag in lags]
    return max(found, key=lambda hit: abs(hit[0]))


def ccf_sig(
    x: np.ndarray, y: np.ndarray, max_lag: int = 20, alpha: float = 0.05
) -> CCFResult:
    """
    Strongest correlation over lags, positive or negative, with its interval.

    A positive lag means that ``x`` follows ``y``. The interval allows for
    autocorrelation and for having searched ``2 * max_lag + 1`` lags, by Sidak's
    correction. ``alpha`` is the chance that any lag looks significant when none is.
    """
    x, y = _pair(x, y)
    r, lag = _strongest(x, y, max_lag)
    n_eff = effective_sample_size(*_lagged(x, y, lag))
    each = -math.expm1(math.log1p(-alpha) / (2 * max_lag + 1))
    low, high = fisher_z_ci(r, n_eff, each) if n_eff > 3 else (-1.0, 1.0)
    return CCFResult(
        r=r, lag=lag, n_eff=n_eff, ci=(low, high), alpha=alpha, sig=low > 0 or high < 0
    )


def ccf_perm_pvalue(
    x: np.ndarray, y: np.ndarray, max_lag: int = 20, n_perm: int = 1000, rng=None
) -> float:
    """
    P-value of the strongest correlation over lags, from circular shifts of ``y``.

    Shifting by more than the lags searched breaks the link and keeps the
    autocorrelation of both series, which should be stationary and long. With AR(1)
    noise of coefficient 0.9 a nominal 5% is 11% at 300 samples and 5% at 1,500.
    """
    x, y = _pair(x, y)
    n = len(x)
    if n < 4 * max_lag + 10:
        raise ValueError(f"need at least {4 * max_lag + 10} samples, got {n}")
    rng = np.random.default_rng(rng)
    seen = abs(_strongest(x, y, max_lag)[0])
    shifts = rng.integers(2 * max_lag + 1, n - 2 * max_lag, size=n_perm)
    hits = sum(
        abs(_strongest(x, np.roll(y, shift), max_lag)[0]) >= seen for shift in shifts
    )
    return (hits + 1) / (n_perm + 1)


def fdr_bh(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Which p-values to reject at false discovery rate ``alpha``, in any shape."""
    p = np.asarray(p, float)
    ranked = np.sort(p, axis=None)
    passed = np.flatnonzero(ranked <= alpha * np.arange(1, p.size + 1) / p.size)
    if len(passed) == 0:
        return np.zeros(p.shape, dtype=bool)
    return p <= ranked[passed[-1]]


def surrogate_circular(x: np.ndarray, rng=None) -> np.ndarray:
    """The series started at a random sample and wrapped around."""
    x = np.asarray(x, float)
    return np.roll(x, int(np.random.default_rng(rng).integers(0, len(x))))


def surrogate_phase(x: np.ndarray, rng=None) -> np.ndarray:
    """A series with the power spectrum of ``x`` and random phases."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(rng)
    spectrum = np.fft.rfft(x)
    turn = np.exp(1j * rng.uniform(-np.pi, np.pi, size=len(spectrum)))
    turn[0] = 1
    if len(x) % 2 == 0:
        turn[-1] = 1  # the Nyquist term of a real series is real
    return np.fft.irfft(spectrum * turn, n=len(x))


def iaaft(x: np.ndarray, iters: int = 50, rng=None) -> np.ndarray:
    """Iterative amplitude adjusted Fourier transform.

    Each iteration imposes the amplitude spectrum of ``x`` on the working
    series, then restores the exact value distribution of ``x`` by rank. The
    result is always a permutation of ``x`` whose power spectrum approaches
    that of ``x`` as ``iters`` grows.

    Uses the Rust implementation if available.

    See :func:`iaaft_legacy` for the pre-0.10 behaviour, which did not restore
    the original amplitudes.
    """
    if _iaaft_rs is not None:
        seed = int(rng) if rng is not None else 3363
        return _iaaft_rs(x, iters, seed)
    # Python fallback
    rng = np.random.default_rng(None if rng is None else rng)
    x = np.asarray(x, float)
    sorted_x = np.sort(x)
    y = sorted_x[np.argsort(rng.standard_normal(x.size))]
    Xmag = np.abs(np.fft.rfft(x))
    for _ in range(iters):
        Y = np.fft.rfft(y)
        Y = Xmag * np.exp(1j * np.angle(Y))
        y = np.fft.irfft(Y, n=x.size)
        # Amplitude adjustment: give each position the original value whose
        # rank matches the rank y holds there.
        y = sorted_x[np.argsort(np.argsort(y))]
    return y


def iaaft_legacy(x: np.ndarray, iters: int = 50, rng=None) -> np.ndarray:
    """The pre-0.10 ``iaaft``, kept only to reproduce previously published results.

    This is **not** IAAFT. Its rank-matching step assigns the working series'
    own sorted values rather than those of ``x``, so the surrogate carries the
    rank ordering of ``x`` and the amplitudes of the spectrum-corrected series;
    it never restores the value distribution of ``x``. Prefer :func:`iaaft`.
    """
    if _iaaft_legacy_rs is not None:
        seed = int(rng) if rng is not None else 3363
        return _iaaft_legacy_rs(x, iters, seed)
    # Python fallback
    rng = np.random.default_rng(None if rng is None else rng)
    x = np.asarray(x, float)
    y = np.sort(x)[np.argsort(rng.standard_normal(x.size))]
    Xmag = np.abs(np.fft.rfft(x))
    for _ in range(iters):
        Y = np.fft.rfft(y)
        Y = Xmag * np.exp(1j * np.angle(Y))
        y = np.fft.irfft(Y, n=x.size)
        y = np.sort(y)[np.argsort(np.argsort(x))]
    return y


def motif_zscore(G: nx.Graph, stat_fn, n_surr: int = 200, rng=None) -> dict:
    """
    Z-score of a graph statistic against rewired graphs of the same degrees.

    ``z`` is 0 if every rewired graph has the value of ``G``, as when its degrees
    allow no other graph.
    """
    rng = np.random.default_rng(rng)
    value = float(stat_fn(G))
    links = G.number_of_edges()
    values = []
    for _ in range(n_surr):
        rewired = nx.Graph(G) if not G.is_directed() else nx.DiGraph(G)
        swap = nx.directed_edge_swap if G.is_directed() else nx.double_edge_swap
        try:
            seed = int(rng.integers(2**31))
            swap(rewired, nswap=5 * links, max_tries=100 * max(links, 1), seed=seed)
        except nx.NetworkXException:
            # Too few edges, or no more legal swaps. Those done so far stand.
            pass
        values.append(float(stat_fn(rewired)))
    mu, sd = float(np.mean(values)), float(np.std(values, ddof=1))
    if sd > 1e-12 * (1 + abs(mu)):
        z = (value - mu) / sd
    else:
        z = 0.0 if math.isclose(value, mu, abs_tol=1e-9) else math.copysign(
            math.inf, value - mu
        )
    return {"value": value, "mu": mu, "sd": sd, "z": z}


def rqa_measures(A: np.ndarray, lmin: int = 2) -> dict:
    """Recurrence rate, determinism and mean diagonal line, see :func:`rqa_full`."""
    found = rqa_full(A, lmin=lmin)
    return {key: found[key] for key in ("RR", "DET", "L")}


def partial_corr(X: np.ndarray) -> np.ndarray:
    """Correlation of each pair of rows of ``X`` given all other rows."""
    X = np.asarray(X, float)
    precision = np.linalg.pinv(np.corrcoef(X))
    size = np.sqrt(np.diag(precision))
    out = -precision / np.outer(size, size)
    np.fill_diagonal(out, 1.0)
    return out


def partial_corr_sig(R: np.ndarray, n: int, alpha: float = 0.05) -> np.ndarray:
    """
    Which partial correlations differ from zero, each at level ``alpha``.

    ``R`` is from :func:`partial_corr` on ``n`` independent samples. Given the
    ``p - 2`` other rows, Fisher's z has variance ``1 / (n - p - 1)``.
    """
    R = np.asarray(R, float)
    free = n - len(R) - 1
    if free < 1:
        raise ValueError(f"{len(R)} series need more than {len(R) + 1} samples")
    z = np.arctanh(np.clip(R, -1 + 1e-15, 1 - 1e-15))
    sig = np.abs(z) * math.sqrt(free) > st.norm.isf(alpha / 2)
    np.fill_diagonal(sig, False)
    return sig


def link_mask_from_distance(
    D: np.ndarray, target_density: float
) -> Tuple[np.ndarray, float]:
    D = np.asarray(D, float)
    tri = D[np.triu_indices_from(D, 1)]
    eps = float(np.quantile(tri, target_density))
    A = (D <= eps).astype(int)
    np.fill_diagonal(A, 0)
    A = np.maximum(A, A.T)
    return A, eps


def _embed_fixed_length(
    x: np.ndarray, dim: int, tau: int, length: int
) -> np.ndarray:
    """Delay-embed `x` into `dim` columns of exactly `length` rows.

    ``E[:, i] = x[i*tau : i*tau + length]``, so a row is a state vector. The
    length is supplied rather than derived because the embedding-dimension
    criteria compare an m- and an (m+1)-dimensional reconstruction of the *same*
    points, which requires both to have the same number of rows.
    """
    out = np.empty((length, dim), dtype=float)
    for i in range(dim):
        out[:, i] = x[i * tau : i * tau + length]
    return out


#: Separations below this fraction of the standard deviation are rounding error.
_SAME = 1e-12


def _nearest_neighbour(
    points: np.ndarray, *, chebyshev: bool = False, beyond: float = -1.0, block=256
):
    """Nearest neighbour of each row farther away than ``beyond``, not itself.

    Returns ``(distances, indices)``, with infinite distance where there is none.
    Evaluated in row blocks to bound peak memory.
    """
    n_points = points.shape[0]
    distances = np.empty(n_points, dtype=float)
    indices = np.empty(n_points, dtype=np.intp)
    for start in range(0, n_points, block):
        stop = min(start + block, n_points)
        diff = points[start:stop, None, :] - points[None, :, :]
        if chebyshev:
            apart = np.abs(diff).max(axis=2)
        else:
            apart = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        rows = np.arange(stop - start)
        apart[rows, np.arange(start, stop)] = np.inf
        apart[apart <= beyond] = np.inf
        nearest = np.argmin(apart, axis=1)
        indices[start:stop] = nearest
        distances[start:stop] = apart[rows, nearest]
    return distances, indices


def false_nearest_neighbors(
    x: np.ndarray, m_max: int = 10, tau: int = 1, Rtol: float = 10.0, Atol: float = 2.0
):
    """False-nearest-neighbour fraction for embedding dimensions ``1..m_max-1``.

    Kennel, Brown & Abarbanel (1992). With ``d`` the distance to the nearest
    neighbour and ``a`` the separation the next coordinate adds, the neighbour is
    false if ``a / d > Rtol``, or if ``sqrt(d**2 + a**2) / std(x) > Atol``. Neither
    depends on the units of ``x``. Dimensions with fewer than two embedded points
    score 1.0.

    Uses the Rust implementation when available. The NumPy path below computes
    the same thing.
    """
    if _fnn_rs is not None:
        return _fnn_rs(x, m_max, tau, Rtol, Atol)
    x = np.asarray(x, float)
    if m_max < 2:
        raise ValueError("m_max >= 2")
    size = np.std(x)
    out = np.ones(m_max - 1)
    for m in range(1, m_max):
        length = x.size - m * tau
        if length < 2:
            continue
        d, j = _nearest_neighbour(_embed_fixed_length(x, m, tau, length))
        ahead = x[m * tau :]
        added = np.abs(ahead - ahead[j])
        false = added > np.maximum(Rtol * d, _SAME * size)
        false |= np.sqrt(d * d + added * added) > Atol * size
        out[m - 1] = np.count_nonzero(false) / length
    return out


def cao_e1_e2(x: np.ndarray, m_max: int = 10, tau: int = 1):
    """Cao's E1 and E2 for embedding dimensions ``1..m_max-1``.

    Cao (1997). ``E(m)`` is the mean factor by which one more coordinate stretches
    the distance to the nearest neighbour, in the maximum norm, and
    ``E1(m) = E(m+1) / E(m)``. ``E*(m)`` is the mean separation that coordinate
    adds, and ``E2(m) = E*(m+1) / E*(m)``. E1 levels off near 1 once ``m`` is
    sufficient. E2 is near 1 at every ``m`` for independent noise and departs from
    it at some ``m`` for a deterministic series. Both are free of units.

    Uses the Rust implementation when available. The NumPy path below computes
    the same thing.
    """
    if _cao_rs is not None:
        return _cao_rs(x, m_max, tau)
    x = np.asarray(x, float)
    if m_max < 2:
        raise ValueError("m_max >= 2")
    same = _SAME * np.std(x)
    stretch, gap = np.full((2, m_max), np.nan)
    for m in range(1, m_max + 1):
        length = x.size - m * tau
        if length < 2:
            continue
        points = _embed_fixed_length(x, m, tau, length)
        d, j = _nearest_neighbour(points, chebyshev=True, beyond=same)
        found = np.isfinite(d)
        if not found.any():
            continue
        ahead = x[m * tau :]
        added = np.abs(ahead - ahead[j])[found]
        stretch[m - 1] = np.mean(np.maximum(added, d[found]) / d[found])
        gap[m - 1] = np.mean(added)
    with np.errstate(divide="ignore", invalid="ignore"):
        return stretch[1:] / stretch[:-1], gap[1:] / gap[:-1]


def permutation_entropy(x: np.ndarray, order: int = 3, delay: int = 1) -> float:
    """
    Entropy of the ordinal patterns of ``x``, from 0 to 1.

    Bandt and Pompe (2002). Patterns take ``order`` samples ``delay`` apart and
    start at every sample. Equal values rank in order of time.
    """
    from ..core.transition import ordinal_patterns

    if order < 2:
        raise ValueError("order must be >= 2")
    labels = ordinal_patterns(np.asarray(x, dtype=float), order, delay)
    if len(labels) == 0:
        raise ValueError("Series too short for chosen order.")
    p = np.bincount(labels) / len(labels)
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(order))) + 0.0


def _runs(line: np.ndarray) -> np.ndarray:
    """Lengths of the unbroken runs of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], line, [False]])))
    return edges[1::2] - edges[::2]


def rqa_full(A: np.ndarray, lmin: int = 2, vmin: int = 2) -> dict:
    """
    Recurrence quantification of a square matrix (Marwan et al. 2007).

    RR is the share of recurrent pairs, DET and LAM the share of recurrent points on
    diagonal lines of at least ``lmin`` and vertical ones of at least ``vmin``, L and
    TT the mean lengths of those lines, Lmax the longest diagonal, and ENTR the
    entropy of the diagonal lengths in nats.

    A state always recurs with itself. If the whole main diagonal is set it is left
    out, so a matrix gives the same RR, DET, L, Lmax and ENTR with or without it.
    """
    B = np.asarray(A) > 0
    n = len(B)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"A must be square, got shape {B.shape}")
    own = bool(np.diag(B).all())
    points = int(B.sum()) - (n if own else 0)
    pairs = n * n - (n if own or not np.diag(B).any() else 0)
    diagonal = [_runs(np.diag(B, k)) for k in range(1 - n, n) if k or not own]
    diagonal = np.concatenate([np.empty(0, dtype=int), *diagonal])
    vertical = np.concatenate([_runs(column) for column in B.T])
    long, tall = diagonal[diagonal >= lmin], vertical[vertical >= vmin]
    share = np.bincount(long)[1:] / max(1, len(long)) if len(long) else np.empty(0)
    share = share[share > 0]
    return {
        "RR": points / pairs if pairs else 0.0,
        "DET": float(long.sum() / points) if points else 0.0,
        "L": float(long.mean()) if len(long) else 0.0,
        "Lmax": int(diagonal.max(initial=0)),
        "ENTR": float(-(share * np.log(share)).sum()) + 0.0,
        "LAM": float(tall.sum() / vertical.sum()) if len(vertical) else 0.0,
        "TT": float(tall.mean()) if len(tall) else 0.0,
    }
