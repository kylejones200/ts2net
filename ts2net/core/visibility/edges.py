"""
One entry point for visibility edges, whichever backend computes them.

Every builder, plot and statistic in the package takes its edges from here, so
they cannot disagree about which samples see each other.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..backend import resolve_compute_backend

VisibilityKind = Literal["hvg", "nvg"]


def horizon(limit: int | None) -> int | None:
    """Normalize a horizon: ``None``, zero and negative all mean unlimited."""
    return None if limit is None or limit <= 0 else int(limit)


def sample_times(t: Any, n: int) -> NDArray[np.float64]:
    """
    Times of ``n`` samples as increasing floats.

    Dates become whole multiples of their greatest common step, so they compare
    exactly.
    """
    times = np.asarray(t)
    if times.dtype == object:
        import pandas as pd

        times = pd.DatetimeIndex(pd.to_datetime(t, utc=True)).tz_localize(None).values
    if times.shape != (n,):
        raise ValueError(f"t has shape {times.shape} for {n} samples")
    if times.dtype.kind in "mM":
        if np.isnat(times).any():
            raise ValueError("t contains missing times")
        whole = (times - times[:1]).astype("timedelta64[ns]").astype(np.int64)
        times = whole // max(int(np.gcd.reduce(whole)), 1)
    times = times.astype(np.float64)
    if not np.isfinite(times).all():
        raise ValueError("t contains NaN or infinity")
    if (np.diff(times) <= 0).any():
        raise ValueError("t must be strictly increasing")
    return times


def visibility_edges(
    x: NDArray[np.float64],
    kind: VisibilityKind,
    *,
    limit: int | None = None,
    max_edges: int | None = None,
    max_edges_per_node: int | None = None,
    t: NDArray[np.float64] | None = None,
    backend: str = "auto",
) -> tuple[NDArray[np.int64], bool]:
    """
    Visibility edges of ``x``.

    Visibility is strict: a sample that reaches the line of sight blocks it.
    Slopes that rounding of the input could swap count as equal, so decimal
    data gives the graph of the decimals and not of their nearest doubles.

    Parameters
    ----------
    x : array (n,)
        Finite samples.
    kind : {"hvg", "nvg"}
        Horizontal or natural visibility.
    limit : int, optional
        Longest span of an edge, in samples.
    max_edges, max_edges_per_node : int, optional
        NVG only. Stop after this many edges in total, or from each earlier end.
    t : array (n,), optional
        NVG only. Increasing sample times. Samples are one apart if omitted.
    backend : str, default "auto"
        See :func:`ts2net.core.backend.resolve_compute_backend`.

    Returns
    -------
    edges : array (m, 2)
        Pairs ``i < j`` in lexicographic order.
    truncated : bool
        Whether ``max_edges`` cut the graph short.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    limit = horizon(limit)
    max_edges = horizon(max_edges)
    max_edges_per_node = horizon(max_edges_per_node)

    if resolve_compute_backend(backend) == "rust":
        import ts2net_rs

        if kind == "hvg":
            return ts2net_rs.hvg_edges(x, limit), False
        if max_edges is None and max_edges_per_node is None:
            return ts2net_rs.nvg_edges_sweepline(x, limit, t), False
        return ts2net_rs.nvg_edges_capped(x, limit, max_edges, max_edges_per_node, t)

    truncated = False
    if kind == "hvg":
        from .hvg import _hvg_edges_numba

        rows, cols, _ = _hvg_edges_numba(x, False, limit or -1)
    else:
        from .nvg import _nvg_edges_numba

        rows, cols, _, truncated = _nvg_edges_numba(
            x,
            False,
            limit or -1,
            max_edges or -1,
            max_edges_per_node or -1,
            np.arange(len(x), dtype=np.float64) if t is None else t,
        )
    order = np.lexsort((cols, rows))
    return np.column_stack([rows[order], cols[order]]), bool(truncated)
